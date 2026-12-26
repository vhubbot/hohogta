// wasm/platform/graphics/wgpu_worker.js
//
// The GPU worker of the wasm port: a plain JS worker (Node worker_threads or a browser dedicated worker) that owns the
// WebGPU device and executes the command stream the game writes into a ring buffer in the shared wasm memory.
//
// Why a separate worker and not calls from the game's render pthread:
//  - WebGPU objects cannot cross threads, but D3D11 resources are created by any engine thread (streaming, main, render).
//    The game threads only emit commands; every WebGPU object lives here.
//  - WebGPU is asynchronous (device creation, mapAsync, onSubmittedWorkDone); this worker has a normal event loop, the
//    game's blocking C++ threads never have to yield to JS. They wait on a futex/fence word in the ring when they need a
//    result (readback, occlusion query).
//
// Protocol (see wgpu_backend.h for the C++ producer; keep both in sync):
//   ring header, int32 words at the ring base address:
//     [0] head  byte offset of the next free byte (written by the producer(s) under a lock, published with release)
//     [1] tail  byte offset of the next unread command (written by this worker)
//     [2] state 0 = starting, 1 = running, 2 = failed (commands are drained and dropped)
//     [3] executed command counter (statistics)
//     [4] error counter (WebGPU validation errors reported by the device)
//   commands start at byte offset RING_DATA; each command = 2 header words (opcode, payload word count) + payload words.
//   opcode WRAP: the producer continues at RING_DATA.
//
// Node needs the `webgpu` npm package (Dawn). Its location: env WGPU_NODE_MODULE, default D:/wasm_build/shaders/node/node_modules/webgpu.

'use strict';

const RING_DATA = 64;
// keep in sync with wgpu_backend.h
const OP = {
	NOP: 0, WRAP: 1, INIT: 2, CREATE_TEXTURE: 3, DESTROY_OBJECT: 4, CLEAR_RT: 5, CLEAR_DS: 6, PRESENT: 7, FENCE: 8,
	SCREENSHOT: 9, LOG: 10, CREATE_BUFFER: 11, UPLOAD_BUFFER: 12, UPLOAD_TEXTURE: 13, CREATE_SHADER: 14, CREATE_LAYOUT: 15,
	CREATE_STATE: 16, CREATE_SRV: 17, SET_SHADER: 18, SET_INPUT_LAYOUT: 19, SET_TOPOLOGY: 20, SET_VERTEX_BUFFERS: 21,
	SET_INDEX_BUFFER: 22, SET_CBUFFERS: 23, SET_SRVS: 24, SET_SAMPLERS: 25, SET_RENDER_TARGETS: 26, SET_BLEND: 27,
	SET_DEPTH_STENCIL: 28, SET_RASTER: 29, SET_VIEWPORTS: 30, SET_SCISSORS: 31, DRAW: 32, CLEAR_STATE: 33,
	COPY_REGION: 34, COPY_RESOURCE: 35, RESOLVE: 36, CREATE_UAV: 37, SET_UAVS: 38, DISPATCH: 39, CLEAR_UAV: 40, GENERATE_MIPS: 41, READBACK: 42, COPY_COUNTER: 43, CREATE_QUERY: 44, BEGIN_QUERY: 45, END_QUERY: 46, UPLOAD_BUFFER_NO_OVERWRITE: 47,
	ROADSTER_FX: 48,
};

const isNode = typeof process !== 'undefined' && !!(process.versions && process.versions.node);
let parentPort = null;
if (isNode) parentPort = require('worker_threads').parentPort;

function post(msg) { if (parentPort) parentPort.postMessage(msg); else self.postMessage(msg); }
// fs.writeSync: process.stderr in a worker is proxied through the main thread, whose event loop the blocked game never runs
function logLine(s) {
	if (isNode) { require('fs').writeSync(2, '[wgpu] ' + s + '\n'); return; }
	console.log('[wgpu] ' + s);
	// with ?log=1 on the page (loader.js puts it in this worker's URL) the page forwards it to the dev server (index.html, 'game-log'): a synchronous POST here stalled
	// this worker for a network round trip (remote players: tens of ms)
	if (logLine.remote === undefined) logLine.remote = new URLSearchParams(self.location.search).get('log') === '1';
	if (logLine.remote) try { (logLine.bc || (logLine.bc = new BroadcastChannel('game-log'))).postMessage('[wgpu] ' + s); } catch (e) { /* no channel */ }
}

// ---- D3D11 (DXGI) -> WebGPU formats ----------------------------------------------------------------------------------
// DXGI_FORMAT numbers. `ds` = the texture is bound as a depth-stencil target. Typeless formats pick the format the game
// most plausibly views them as; `views` are extra view formats (sRGB reinterpretation).
const DXGI = {
	R32G32B32A32_FLOAT: 2, R32G32B32_FLOAT: 6, R16G16B16A16_TYPELESS: 9, R16G16B16A16_FLOAT: 10, R16G16B16A16_UNORM: 11,
	R32G32_FLOAT: 16, R32G8X24_TYPELESS: 19, D32_FLOAT_S8X24_UINT: 20, R10G10B10A2_TYPELESS: 23, R10G10B10A2_UNORM: 24,
	R11G11B10_FLOAT: 26, R8G8B8A8_TYPELESS: 27, R8G8B8A8_UNORM: 28, R8G8B8A8_UNORM_SRGB: 29, R16G16_TYPELESS: 33,
	R16G16_FLOAT: 34, R16G16_UNORM: 35, R32_TYPELESS: 39, D32_FLOAT: 40, R32_FLOAT: 41, R24G8_TYPELESS: 44,
	D24_UNORM_S8_UINT: 45, R8G8_TYPELESS: 48, R8G8_UNORM: 49, R16_TYPELESS: 53, R16_FLOAT: 54, D16_UNORM: 55,
	R8_TYPELESS: 60, R8_UNORM: 61, BC1_TYPELESS: 70, BC1_UNORM: 71, BC1_UNORM_SRGB: 72, BC2_TYPELESS: 73, BC2_UNORM: 74,
	BC2_UNORM_SRGB: 75, BC3_TYPELESS: 76, BC3_UNORM: 77, BC3_UNORM_SRGB: 78, BC4_TYPELESS: 79, BC4_UNORM: 80,
	BC5_TYPELESS: 82, BC5_UNORM: 83, B8G8R8A8_UNORM: 87, B8G8R8X8_UNORM: 88, B8G8R8A8_TYPELESS: 90,
	B8G8R8A8_UNORM_SRGB: 91, BC6H_TYPELESS: 94, BC6H_UF16: 95, BC7_TYPELESS: 97, BC7_UNORM: 98, BC7_UNORM_SRGB: 99,
};
const BIND_SRV = 0x8, BIND_RT = 0x20, BIND_DS = 0x40, BIND_UAV = 0x80;

function mapFormat(f, bind) {
	const ds = (bind & BIND_DS) !== 0;
	switch (f) {
	case DXGI.R32G32B32A32_FLOAT: return { format: 'rgba32float' };
	case DXGI.R16G16B16A16_TYPELESS: case DXGI.R16G16B16A16_FLOAT: return { format: 'rgba16float' };
	// rgba16unorm is a texture-formats-tier1 format (requested at device creation). The head blend's DXT1 compressor writes the 16-bit words of BC1 blocks (colour endpoints, selector bits) into this
	// format and copies them into the BC1 texture (copyThroughBuffer): stored as half floats the words came out as garbage blocks (the corrupt, blue-green faces of the character creator).
	case DXGI.R16G16B16A16_UNORM: return { format: device && device.features && device.features.has('texture-formats-tier1') ? 'rgba16unorm' : 'rgba16float' };
	case DXGI.R32G32_FLOAT: return { format: 'rg32float' };
	case DXGI.R10G10B10A2_TYPELESS: case DXGI.R10G10B10A2_UNORM: return { format: 'rgb10a2unorm' };
	case DXGI.R11G11B10_FLOAT: return { format: 'rg11b10ufloat' };
	case DXGI.R8G8B8A8_TYPELESS: case DXGI.R8G8B8A8_UNORM: return { format: 'rgba8unorm', views: ['rgba8unorm-srgb'] };
	case DXGI.R8G8B8A8_UNORM_SRGB: return { format: 'rgba8unorm-srgb', views: ['rgba8unorm'] };
	case DXGI.B8G8R8A8_TYPELESS: case DXGI.B8G8R8A8_UNORM: case DXGI.B8G8R8X8_UNORM: return { format: 'bgra8unorm', views: ['bgra8unorm-srgb'] };
	case DXGI.B8G8R8A8_UNORM_SRGB: return { format: 'bgra8unorm-srgb', views: ['bgra8unorm'] };
	case DXGI.R16G16_TYPELESS: case DXGI.R16G16_FLOAT: case DXGI.R16G16_UNORM: return { format: 'rg16float' };
	case DXGI.R32_TYPELESS: return { format: ds ? 'depth32float' : 'r32float' };
	case DXGI.D32_FLOAT: return { format: 'depth32float' };
	case DXGI.R32_FLOAT: return { format: 'r32float' };
	case DXGI.R32G8X24_TYPELESS: case DXGI.D32_FLOAT_S8X24_UINT: return { format: 'depth32float-stencil8' };
	case DXGI.R24G8_TYPELESS: case DXGI.D24_UNORM_S8_UINT: return { format: 'depth24plus-stencil8' };
	case DXGI.R8G8_TYPELESS: case DXGI.R8G8_UNORM: return { format: 'rg8unorm' };
	case DXGI.R16_TYPELESS: return { format: ds ? 'depth16unorm' : 'r16float' };
	case DXGI.D16_UNORM: return { format: 'depth16unorm' };
	case DXGI.R16_FLOAT: return { format: 'r16float' };
	case DXGI.R8_TYPELESS: case DXGI.R8_UNORM: return { format: 'r8unorm' };
	case 63: return { format: 'r8snorm' };
	case 51: return { format: 'rg8snorm' };
	case 31: return { format: 'rgba8snorm' };
	case 67: return { format: 'rgb9e5ufloat' };
	case 65: return { format: 'rgba8unorm', a8: true };		// A8_UNORM: sampled as (0,0,0,a); expanded to rgba8 on upload (no texture swizzle in WebGPU)
	case 56: return { format: 'depth16unorm' };
	case 21: case 22: case 46: case 47: return { format: 'depth24plus-stencil8' };		// depth/stencil views of a depth texture: the view aspect selects the plane
	case DXGI.BC1_TYPELESS: case DXGI.BC1_UNORM: return { format: 'bc1-rgba-unorm', views: ['bc1-rgba-unorm-srgb'] };
	case DXGI.BC1_UNORM_SRGB: return { format: 'bc1-rgba-unorm-srgb', views: ['bc1-rgba-unorm'] };
	case DXGI.BC2_TYPELESS: case DXGI.BC2_UNORM: return { format: 'bc2-rgba-unorm', views: ['bc2-rgba-unorm-srgb'] };
	case DXGI.BC2_UNORM_SRGB: return { format: 'bc2-rgba-unorm-srgb', views: ['bc2-rgba-unorm'] };
	case DXGI.BC3_TYPELESS: case DXGI.BC3_UNORM: return { format: 'bc3-rgba-unorm', views: ['bc3-rgba-unorm-srgb'] };
	case DXGI.BC3_UNORM_SRGB: return { format: 'bc3-rgba-unorm-srgb', views: ['bc3-rgba-unorm'] };
	case DXGI.BC4_TYPELESS: case DXGI.BC4_UNORM: return { format: 'bc4-r-unorm' };
	case DXGI.BC5_TYPELESS: case DXGI.BC5_UNORM: return { format: 'bc5-rg-unorm' };
	case DXGI.BC6H_TYPELESS: case DXGI.BC6H_UF16: return { format: 'bc6h-rgb-ufloat' };
	case DXGI.BC7_TYPELESS: case DXGI.BC7_UNORM: return { format: 'bc7-rgba-unorm', views: ['bc7-rgba-unorm-srgb'] };
	case DXGI.BC7_UNORM_SRGB: return { format: 'bc7-rgba-unorm-srgb', views: ['bc7-rgba-unorm'] };
	default: logOnce('fmt' + f, 'no WebGPU format for DXGI ' + f + ' (using rgba8unorm)'); return { format: 'rgba8unorm' };
	}
}

const hasStencil = (format) => format === 'depth24plus-stencil8' || format === 'depth32float-stencil8' || format === 'stencil8';
const isDepth = (format) => format.startsWith('depth') || format === 'stencil8';
const isDepthTex = (t) => t.isDepthFmt !== undefined ? t.isDepthFmt : (t.isDepthFmt = isDepth(t.format));		// per texture object, computed once (hot paths)

// ---- state --------------------------------------------------------------------------------------------------------------
let gpu = null, adapter = null, device = null;
let mem = null, memBuffer = null, i32 = null, u32 = null, f32 = null, u8 = null, ringBase = 0, ringSize = 0;
let canvas = null, canvasCtx = null, canvasFormat = null, blit = null, canvasConfigured = false;
let fpsChannel = null, fpsOverlayN = 0, fpsOverlayT = 0;
let encoder = null, pass = null, passKey = '';
let errorCount = 0, errorCount0 = 0, clampedDraws = 0, clampedDraws0 = 0;
const errorKinds = new Map();		// normalised message -> { n, msg }
function dumpErrors() { for (const [k, e] of [...errorKinds].sort((a, b) => b[1].n - a[1].n).slice(0, 15)) logLine('  error x' + e.n + ': ' + e.msg.slice(0, 300)); }
let drawCount = 0, skippedDraws = 0;
// What the GPU was given in the last frames, for the log when the device is lost (2026-11-10: "DXGI_ERROR_DEVICE_HUNG", Windows reset the driver after a GPU job ran too
// long, three times while joining Online on an Intel GPU, and the log could not say what it was). Per frame: draws, vertices (count x instances), the biggest draw with its
// shaders and target size, indirect draws, compute dispatches and the biggest one, the frame's wall time. A few additions per draw.
const hangRing = [];
// 2026-11-18: the same PC (Intel gen-12lp) lost the device 3 more times while loading with only 1-12 draws a frame, so the frames also count their texture uploads (number,
// bytes, the biggest) and buffer writes, and the report says how many pipelines were compiling.
const newHangFrame = () => ({ draws: 0, verts: 0, maxV: 0, maxLabel: '', indirect: 0, disp: 0, maxGroups: 0, maxCs: '', tex: 0, texB: 0, maxTex: 0, maxTexLabel: '', bufB: 0, t0: performance.now(), ms: 0 });
let hangCur = newHangFrame();
const hangFrameText = (f) => f.draws + ' draws, ' + Math.round(f.verts / 1000) + 'k vertices, biggest ' + Math.round(f.maxV / 1000) + 'k: ' + (f.maxLabel || '-') +
	(f.indirect ? ', ' + f.indirect + ' indirect' : '') + (f.disp ? ', ' + f.disp + ' dispatches, biggest ' + f.maxGroups + ' groups: ' + f.maxCs : '') +
	(f.tex ? ', ' + f.tex + ' texture uploads ' + (f.texB / 1048576).toFixed(1) + ' MB (biggest ' + f.maxTexLabel + ')' : '') + (f.bufB ? ', buffer writes ' + (f.bufB / 1048576).toFixed(1) + ' MB' : '') +
	(f.ms ? ', ' + f.ms.toFixed(0) + ' ms' : ' (unfinished)');
let lastPresentDraws = 0, progressChannel = null, worldSent = false;
let worldSince = 0, worldClean = 0, worldSkips0 = 0, worldNoteT = 0, skipsAtPresent = 0;		// present(): the title screen stays up until frames stop skipping draws
// id -> object (texture, buffer, shader, layout, srv, state); ids are unique across kinds. Ids come from one counter in wgpu_backend.cpp (AllocId) and are never reused, so a plain
// array indexed by id holds them (dense, small gaps): a draw looks up ~15 objects, and an element load is several times cheaper than Map.get.
class IdTable {
	constructor() { this.a = []; this.n = 0; }
	get(id) { return this.a[id]; }
	set(id, v) { if (this.a[id] === undefined) this.n++; this.a[id] = v; return this; }
	delete(id) { if (this.a[id] === undefined) return false; this.a[id] = undefined; this.n--; return true; }
	has(id) { return this.a[id] !== undefined; }
	get size() { return this.n; }
	*values() { for (const v of this.a) if (v !== undefined) yield v; }
}
const objs = new IdTable();

// Index into i32/u32 of a wasm memory address. Not a right shift by 2: JS shifts work on signed 32 bits, so every address at or above 2 GB (the memory starts at 3 GB and objects
// created later in a session live up there) became a negative index; event queries (the engine's GPU fences), occlusion queries and readback flags then never completed.
function w32(addr) { return Math.floor(addr / 4); }
let ringW = 0;		// w32(ringBase)
function refreshViews() {
	if (memBuffer === mem.buffer) return;
	memBuffer = mem.buffer;
	i32 = new Int32Array(memBuffer);
	u32 = new Uint32Array(memBuffer);
	f32 = new Float32Array(memBuffer);
	u8 = new Uint8Array(memBuffer);
}

function getEncoder() { return encoder || (encoder = device.createCommandEncoder()); }
function endPass() { if (pass) { endOcclusionInPass(); pass.end(); pass = null; passKey = ''; applied = {}; passSt = newPassSt(); } }
// What the current pass already has set: the same call twice is skipped (every WebGPU call costs a few microseconds of validation + serialisation)
function newPassSt() { return { pl: null, bg0: null, bg1: null, dyn0: -2, dyn1: -2, vb: [], vbo: [], ib: null, ibFmt: '', ibOff: -1, vp: null, sc: null, bf: null, sref: -1 }; }
let passSt = newPassSt();
// Buffer/texture objects referenced by commands recorded since the last submit carry `enc === encEpoch`; flush() starts a new epoch. (A Set cost a hash insert for every bound
// buffer of every draw; nothing iterates it.)
let encEpoch = 1, submits = 0, submits0 = 0;
const usedInEncoder = { add(o) { if (o) o.enc = encEpoch; }, has(o) { return !!o && o.enc === encEpoch; }, clear() { encEpoch++; } };
const flushReasons = new Map();		// submits per reason since the last fps line
// Readbacks ride along with the next submit instead of one of their own each (2 a frame: the exposure value and a 512x256 PostFX copy; ~0.65 ms of this worker apiece here, a
// submit and a split render pass each): readback() records its copy and waits for the next flush to map it. The game's exposure reads poll (D3D11_MAP_FLAG_DO_NOT_WAIT) and take
// the value a frame later; a reader that blocks stops producing commands, so this worker runs out of work and flushes at once (loop, idle).
let rbWaiters = [];
function flush(reason) {
	const tf0 = performance.now();
	if (encoder || pass) { const r = reason || 'other'; flushReasons.set(r, (flushReasons.get(r) || 0) + 1); }
	endPass();
	if (dirtyChunks.size) flushUniforms();
	const resolves = pendingResolve.length ? recordResolves() : null;		// into this encoder: no command buffer of its own
	if (encoder) { device.queue.submit([encoder.finish()]); encoder = null; onSubmitted(); submits++; counterSlot = 0; }
	if (resolves) mapResolves(resolves);
	if (rbWaiters.length) { const w = rbWaiters; rbWaiters = []; for (const f of w) f(); }		// readback copies recorded before this submit can be mapped now
	if (relocOld.length && !encoder) { for (const b of relocOld.splice(0)) b.destroy(); }		// vertex buffers moved into arenas: their copies are submitted
	fr.flush += performance.now() - tf0;
	usedInEncoder.clear();
}
function logOnce(key, msg) { if (!logOnce.seen) logOnce.seen = new Set(); if (logOnce.seen.has(key)) return; logOnce.seen.add(key); logLine(msg); }

// ---- D3D11 enums -> WebGPU ----------------------------------------------------------------------------------------------
const CMP = [null, 'never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'];
const STENCIL_OP = [null, 'keep', 'zero', 'replace', 'increment-clamp', 'decrement-clamp', 'invert', 'increment-wrap', 'decrement-wrap'];
const BLEND_FACTOR = [null, 'zero', 'one', 'src', 'one-minus-src', 'src-alpha', 'one-minus-src-alpha', 'dst-alpha', 'one-minus-dst-alpha',
	'dst', 'one-minus-dst', 'src-alpha-saturated', null, null, 'constant', 'one-minus-constant', 'src1', 'one-minus-src1', 'src1-alpha', 'one-minus-src1-alpha'];
const BLEND_OP = [null, 'add', 'subtract', 'reverse-subtract', 'min', 'max'];
const TOPOLOGY = { 1: ['point-list', false], 2: ['line-list', false], 3: ['line-strip', true], 4: ['triangle-list', false], 5: ['triangle-strip', true] };
const ADDRESS = [null, 'repeat', 'mirror-repeat', 'clamp-to-edge', 'clamp-to-edge', 'mirror-repeat'];

function vertexFormat(dxgi) {
	switch (dxgi) {
	case 2: return ['float32x4', 16, 'f']; case 6: return ['float32x3', 12, 'f']; case 16: return ['float32x2', 8, 'f']; case 41: return ['float32', 4, 'f'];
	case 3: return ['uint32x4', 16, 'u']; case 7: return ['uint32x3', 12, 'u']; case 17: return ['uint32x2', 8, 'u']; case 42: return ['uint32', 4, 'u'];
	case 4: return ['sint32x4', 16, 'i']; case 8: return ['sint32x3', 12, 'i']; case 18: return ['sint32x2', 8, 'i']; case 43: return ['sint32', 4, 'i'];
	case 10: return ['float16x4', 8, 'f']; case 34: return ['float16x2', 4, 'f'];
	case 11: return ['unorm16x4', 8, 'f']; case 35: return ['unorm16x2', 4, 'f'];
	case 12: return ['uint16x4', 8, 'u']; case 36: return ['uint16x2', 4, 'u'];
	case 13: return ['snorm16x4', 8, 'f']; case 37: return ['snorm16x2', 4, 'f'];
	case 14: return ['sint16x4', 8, 'i']; case 38: return ['sint16x2', 4, 'i'];
	case 28: return ['unorm8x4', 4, 'f']; case 30: return ['uint8x4', 4, 'u']; case 31: return ['snorm8x4', 4, 'f']; case 32: return ['sint8x4', 4, 'i'];
	case 49: return ['unorm8x2', 2, 'f']; case 50: return ['uint8x2', 2, 'u']; case 51: return ['snorm8x2', 2, 'f']; case 52: return ['sint8x2', 2, 'i'];
	case 87: return ['unorm8x4-bgra', 4, 'f']; case 24: return ['unorm10-10-10-2', 4, 'f'];
	default: return null;
	}
}

// D3D11_FILTER: bits 4-5 min, 2-3 mag, 0-1 mip (bit set = linear); 0x80 = comparison; 0x55 with aniso.
function makeSampler(words) {
	if ([1, 2, 3].some((i) => words[i] === 4)) noteApprox('sampler border addressing', 'border colour ' + [7, 8, 9, 10].map((i) => wf(words[i]).toFixed(2)).join(',') + (words[0] & 0x80 ? ' (comparison)' : ''));
	if (wf(words[4]) !== 0) noteApprox('sampler MipLODBias', String(wf(words[4]).toFixed(2)));
	// D3D11_SAMPLER_DESC: Filter, AddressU, AddressV, AddressW, MipLODBias, MaxAnisotropy, ComparisonFunc, BorderColor[4], MinLOD, MaxLOD
	const filter = words[0], aniso = ((filter & 0x7f) === 0x55);
	const d = {
		addressModeU: ADDRESS[words[1]] || 'repeat', addressModeV: ADDRESS[words[2]] || 'repeat', addressModeW: ADDRESS[words[3]] || 'repeat',
		magFilter: (filter >> 2) & 1 ? 'linear' : 'nearest', minFilter: (filter >> 4) & 1 ? 'linear' : 'nearest',
		mipmapFilter: filter & 1 ? 'linear' : 'nearest',
		lodMinClamp: Math.max(0, wf(words[11])), lodMaxClamp: Math.min(32, Math.max(0, wf(words[12]))),
	};
	if (filter & 0x80) d.compare = CMP[words[6]] || 'always';
	if (aniso) { d.magFilter = d.minFilter = d.mipmapFilter = 'linear'; d.maxAnisotropy = Math.max(1, Math.min(16, words[5])); }
	if (d.lodMaxClamp < d.lodMinClamp) d.lodMaxClamp = d.lodMinClamp;
	return device.createSampler(d);
}
const wfBuf = new Float32Array(1), wuBuf = new Uint32Array(wfBuf.buffer);
function wf(w) { wuBuf[0] = w; return wfBuf[0]; }

// ---- WGSL reflection (the translator emits plain declarations) ----------------------------------------------------------------
const DECL = /@group\((\d+)u?\)\s*@binding\((\d+)u?\)\s*var(?:<([^>]*)>)?\s+(\w+)\s*:\s*([^;]+);/g;
function parseWgsl(text) {
	const bindings = [];
	for (const m of text.matchAll(DECL)) {
		const group = +m[1], binding = +m[2], space = (m[3] || '').replace(/\s+/g, ''), type = m[5].trim();
		const b = { group, binding, name: m[4], type };
		if (space === 'uniform') b.kind = 'uniform';
		else if (space.startsWith('storage')) b.kind = space.includes('read_write') ? 'storage' : 'read-only-storage';
		else if (type === 'sampler') b.kind = 'sampler';
		else if (type === 'sampler_comparison') b.kind = 'sampler-comparison';
		else {
			b.kind = 'texture';
			const t = /^texture_(\w+?)(?:<([^>]*)>)?$/.exec(type);
			const name = t ? t[1] : '2d', arg = t && t[2] ? t[2] : 'f32';
			if (name.startsWith('storage_')) { b.kind = 'storage-texture'; b.dim = name.replace('storage_', ''); b.format = arg.split(',')[0].trim(); b.access = arg.includes('read_write') ? 'read-write' : (arg.includes('read') ? 'read-only' : 'write-only'); }
			else if (name.startsWith('depth_')) { b.dim = name.replace('depth_', ''); b.sample = 'depth'; }
			else if (name.startsWith('multisampled_')) { b.dim = '2d'; b.ms = true; b.sample = 'unfilterable-float'; }
			else { b.dim = name; b.sample = arg === 'u32' ? 'uint' : arg === 'i32' ? 'sint' : 'float'; }
			if (b.dim === 'depth_2d') b.dim = '2d';
			b.dim = ({ '2d': '2d', '2d_array': '2d-array', '3d': '3d', 'cube': 'cube', 'cube_array': 'cube-array', '1d': '1d' })[b.dim] || b.dim;
		}
		bindings.push(b);
	}
	// fragment outputs: locations of the return value of `fn main`
	const outputs = [];
	const sig = /@fragment\s*fn\s+main\s*\((?:[^()]|\([^)]*\))*\)\s*->\s*([^{]+)\{/.exec(text);		// parameters contain @location(n)
	if (sig) {
		const r = sig[1];
		const inl = /@location\((\d+)u?\)/.exec(r);
		if (inl) outputs.push(+inl[1]);
		else {
			const st = new RegExp('struct\\s+' + r.trim() + '\\s*\\{([^}]*)\\}').exec(text);
			if (st) for (const m of st[1].matchAll(/@location\((\d+)u?\)/g)) outputs.push(+m[1]);
		}
	}
	return { bindings, outputs };
}

const STAGE_VIS = { 0: 1 /*VERTEX*/, 1: 2 /*FRAGMENT*/, 2: 4 /*COMPUTE*/ };
function layoutEntry(b, stage) {
	const visibility = STAGE_VIS[stage];
	const e = { binding: b.binding, visibility };
	switch (b.kind) {
	case 'uniform': e.buffer = { type: 'uniform', hasDynamicOffset: b.binding !== 15 }; break;		// binding 0 = the packed constant buffers
	case 'storage': e.buffer = { type: 'storage' }; break;
	case 'read-only-storage': e.buffer = { type: 'read-only-storage' }; break;
	case 'sampler': e.sampler = { type: 'filtering' }; break;
	case 'sampler-comparison': e.sampler = { type: 'comparison' }; break;
	case 'texture': e.texture = { sampleType: b.sample, viewDimension: b.dim, multisampled: !!b.ms }; break;
	case 'storage-texture': e.storageTexture = { access: b.access, format: b.format, viewDimension: b.dim }; break;
	}
	return e;
}

// D3D11 shaders use up to 7 constant buffers per stage, WebGPU allows 10 dynamic-offset uniform bindings per pipeline layout.
// Every stage's constant buffers (all the `var<uniform>` except the special-constant table at binding 15) are therefore
// merged into ONE struct bound at binding 0 with one dynamic offset: `cbN_x` -> `cbpack_v.cbN_x`. The runtime copies the
// bound D3D constant buffers back to back into the uniform ring, in binding order, one 16-byte aligned block per member.
function packUniforms(text) {
	const decl = /@group\((\d+)u?\)\s*@binding\((\d+)u?\)\s*var<uniform>\s+(\w+)\s*:\s*(\w+)\s*;/g;
	const members = [];
	let group = 0;
	let out = text.replace(decl, (m, g, b, name, type) => {
		if (+b === 15) return m;
		group = +g;
		const st = new RegExp('struct\\s+' + type + '\\s*\\{([^}]*)\\}').exec(text);
		const arr = st ? /array<[^>]*>,\s*(\d+)u?>/.exec(st[1]) : null;
		members.push({ binding: +b, name, type, size: arr ? +arr[1] * 16 : 16, offset: 0 });
		return '';
	});
	if (!members.length) return { text, pack: null };
	members.sort((a, b) => a.binding - b.binding);
	let off = 0;
	for (const m of members) { m.offset = off; off += m.size; }
	for (const m of members) out = out.replace(new RegExp('\\b' + m.name + '\\b', 'g'), 'cbpack_v.' + m.name);
	const struct = 'struct cbpack_t {\n' + members.map((m) => '  ' + m.name + ' : ' + m.type + ',').join('\n') + '\n}\n@group(' + group + 'u) @binding(0u) var<uniform> cbpack_v : cbpack_t;\n';
	// the struct must follow the member type definitions: insert before the first function / entry point
	const at = out.search(/\n(?:@\w+|fn)\s/);
	out = at < 0 ? out + struct : out.slice(0, at) + '\n' + struct + out.slice(at);
	return { text: out, pack: { members, size: off, group } };
}

// ---- shaders ------------------------------------------------------------------------------------------------------------------
let shaderIndex = null;		// fnv1a64 hex -> { stage, effect, program, ok, consts }
let shaderDir = null;
let shaderUrl = './shaders';		// browser: base URL of the translated shaders (index.json, <hash>.wgsl, <hash>.consts.json)
function loadShaderIndex() {
	if (shaderIndex) return;
	shaderIndex = {};
	shaderDir = isNode ? (process.env.WGPU_SHADER_DIR || 'D:/wasm_build/web/shaders') : shaderUrl;
	if (isNode) {
		try { shaderIndex = JSON.parse(require('fs').readFileSync(shaderDir + '/index.json', 'utf8')); }
		catch (e) { logLine('no shader index at ' + shaderDir + ': ' + e.message); }
	}
}

// Browser: fetch is asynchronous, so the sources of the shaders a draw/dispatch needs are awaited before it is executed.
// An overloaded host answers 503/500/429 (2026-10-06): a shader pack that came back as an error left every draw that needs it unshaded for good. Such an answer, or none, is retried up
// to 8 times with growing, jittered waits (~20 s in all).
async function fetchRetry(url, init) {
	for (let attempt = 0; ; attempt++) {
		let res = null, err = null;
		try { res = await fetch(url, init); } catch (e) { err = e; }
		if (res && res.status < 500 && res.status !== 429) return res;
		if (attempt >= 7) { if (res) return res; throw err; }
		await new Promise((r) => setTimeout(r, Math.min(5000, 300 * 2 ** attempt) * (0.5 + Math.random())));
	}
}
async function fetchText(url) { const r = await fetchRetry(url); return r.ok ? r.text() : null; }
// true when the shaders bound now need nothing fetched (always, once they have been seen): draws and dispatches then skip `await ensureShaderSources()`, which suspended the
// whole command loop for a microtask turn on every draw
function shaderSourcesReady() {
	if (!shaderIndex) return false;
	for (let i = 0; i < 3; i++) { const id = S.shader[i]; if (id) { const o = objs.get(id); if (o && o.fetched === undefined) return false; } }
	return true;
}
// The index is loaded once (one promise shared by every fetch: shaderIndex is only set when it is complete).
let shaderIndexP = null;
function shaderIndexReady() {
	return shaderIndexP || (shaderIndexP = (async () => {
		let idx = {};
		try { idx = JSON.parse(await fetchText(shaderUrl + '/index.json')); } catch (e) { logLine('no shader index at ' + shaderUrl + ': ' + e.message); }
		shaderDir = shaderUrl;
		shaderIndex = idx;
	})());
}
// Shader packs (phase3/make_shader_pack.py): the translated shaders bundled into ~4 MB files grouped by effect (index.json: "p": [pack, offset, wgsl bytes, constants bytes]), so a
// browser makes ~20 requests instead of one or two per shader (~6,000 in a session, each a round trip: minutes against a distant host). A pack is dropped from memory 8 s after
// its last use (the engine creates a burst of shaders per effect; ~70 MB if all stayed); a shader asked for later refetches its pack, or falls back to its own files.
const packs = new Map(), fetchedByHash = new Map();		// pack number -> { p: Promise<Uint8Array | null>, last }; shader hash -> { text, consts } (shared by shader objects with the same hash)
let packDecoder = null, packSweep = 0;
function packBytes(k) {
	let c = packs.get(k);
	if (!c) {
		c = { p: null, last: 0, done: false };
		c.p = fetchRetry(shaderUrl + '/' + (shaderIndex._packs && shaderIndex._packs[k] ? shaderIndex._packs[k].file : 'pack' + k + '.bin')).then((r) => (r.ok ? r.arrayBuffer() : null)).then((b) => (b ? new Uint8Array(b) : null)).catch(() => null).then((u8) => { c.done = true; c.last = performance.now(); return u8; });
		packs.set(k, c);
		if (!packSweep) packSweep = setInterval(() => { const now = performance.now(); for (const [n, x] of packs) if (x.done && now - x.last > 8000) packs.delete(n); }, 4000);
	}
	c.last = performance.now();
	return c.p;
}
async function packShader(rec) {
	const [k, off, wl, cl] = rec.p;
	const u8 = await packBytes(k);
	if (!u8 || u8.length < off + wl + cl) return null;
	packs.get(k) && (packs.get(k).last = performance.now());
	const dec = packDecoder || (packDecoder = new TextDecoder());
	return { text: dec.decode(u8.subarray(off, off + wl)), consts: cl ? JSON.parse(dec.decode(u8.subarray(off + wl, off + wl + cl))) : null };
}
// A shader's sources (WGSL, constant table); sh.fetched is set only when they are here (null: none). Started at most once per shader.
function fetchShaderSource(sh) {
	if (!sh.fetchP) sh.fetchP = (async () => {
		await shaderIndexReady();
		const rec = shaderIndex[sh.hash];
		let fetched = null;
		if (rec && rec.ok) {
			fetched = fetchedByHash.get(sh.hash) || null;
			if (!fetched && rec.p && !(!isNode && new URLSearchParams(self.location.search).get('nopack') === '1')) {		// ?nopack=1 (diagnostics): one request per shader file
				try { fetched = await packShader(rec); } catch (e) { logOnce('packfail' + rec.p[0], 'shader pack ' + rec.p[0] + ' unusable (' + (e && e.message) + '): fetching shaders one by one'); }
			}
			if (!fetched) {
				try {
					const text = await fetchText(shaderDir + '/' + sh.hash + '.wgsl');
					let consts = null;
					if (rec.consts) consts = JSON.parse(await fetchText(shaderDir + '/' + sh.hash + '.consts.json'));
					fetched = { text, consts };
				} catch (e) { logOnce('shaderfetch' + sh.hash, 'shader ' + sh.hash + ' could not be fetched: ' + (e && e.message)); }
			}
			if (fetched) fetchedByHash.set(sh.hash, fetched);
		}
		sh.fetched = fetched;
		shadersReady++;
	})();
	return sh.fetchP;
}
// Prefetch: effects create their shaders long before the first draw that uses them, so the source is requested at creation (CREATE_SHADER) instead of by that draw,
// which suspended the command loop for a whole request per new shader (a network round trip each for remote players, hundreds in the first frames). At most
// SHADER_FETCHES are in flight; a draw that needs a shader not started yet starts it at once (ensureShaderSources).
const SHADER_FETCHES = 16, shaderQueue = [];
let shaderQueueHead = 0, shaderFetching = 0;
function pumpShaderQueue() {
	while (shaderFetching < SHADER_FETCHES && shaderQueueHead < shaderQueue.length) {
		const sh = shaderQueue[shaderQueueHead++];
		if (sh.fetchP) continue;
		shaderFetching++;
		fetchShaderSource(sh).finally(() => { shaderFetching--; pumpShaderQueue(); });
	}
	if (shaderQueueHead === shaderQueue.length) { shaderQueue.length = 0; shaderQueueHead = 0; }
}
function prefetchShader(sh) {
	if (isNode || sh.fetchP) return;
	shaderQueue.push(sh);
	pumpShaderQueue();
}
async function ensureShaderSources() {
	if (isNode) return;
	if (!shaderIndex) await shaderIndexReady();
	for (const id of S.shader) {
		const sh = id ? objs.get(id) : null;
		if (!sh || sh.fetched !== undefined) continue;
		await fetchShaderSource(sh);
	}
}

function a2cModule(prog) {
	if (prog.a2c !== undefined) return prog.a2c;
	prog.a2c = null;
	const re = /(\n\s*main_inner\([^;]*\);)/;
	if (re.test(prog.text)) {
		try { prog.a2c = device.createShaderModule({ code: prog.text.replace(re, '$1\n  if (o0.w < 0.5f) { discard; }') }); } catch (e) { logOnce('a2c' + prog.label, 'alpha-to-coverage variant of ' + prog.label + ' failed: ' + e.message); }
	} else logOnce('a2c' + prog.label, 'alpha-to-coverage: no main_inner call to patch in ' + prog.label);
	return prog.a2c;
}

// Port-side changes to individual translated shaders, keyed by DXBC hash: [exact WGSL text, replacement]. A patch whose text is not
// found is skipped (logged once), leaving the shader as translated.
const SHADER_PATCHES = {
	// deferred_lighting::PS_snow (Online's Christmas snow pass). Rockstar covers only DEFAULT/TERRAIN surfaces (r0.z = that mask, r0.w =
	// stencil material / 8); vehicles (material 2) also get the snow at half strength, so car roofs and bonnets carry some. Peds stay clear.
	'8f36e212e256f950': [['r0.y = (r0.z * r0.y);',
		'r0.y = ((r0.z + select(0.0f, 0.5f, (abs(fma(r0.w, 8.0f, -2.0f)) <= 0.1f))) * r0.y);']],
};
function patchShader(hash, source) {
	const list = SHADER_PATCHES[hash];
	if (!list) return source;
	for (const [from, to] of list) {
		if (source.includes(from)) source = source.replace(from, to);
		else logOnce('shaderpatch' + hash, 'shader patch for ' + hash + ' not applied: text not found');
	}
	return source;
}

function shaderProgram(sh) {
	// lazily load + compile the WGSL of a shader object; returns { module, info, consts } or null
	if (sh.program !== undefined) return sh.program;
	sh.program = null;
	loadShaderIndex();
	const rec = shaderIndex[sh.hash];
	if (!rec || !rec.ok) { logOnce('noshader' + sh.hash, 'no WGSL for ' + STAGE_NAME[sh.stage] + ' shader ' + sh.hash + (rec ? ' (' + rec.effect + '::' + rec.program + ': ' + (rec.error || rec.stage_failed || 'untranslated') + ')' : ' (not in the index)')); return null; }
	const fs = isNode ? require('fs') : null;
	const source = patchShader(sh.hash, isNode ? fs.readFileSync(shaderDir + '/' + sh.hash + '.wgsl', 'utf8') : (sh.fetched && sh.fetched.text));
	if (!source) { logOnce('nosrc' + sh.hash, 'shader source of ' + sh.hash + ' was not fetched'); return null; }
	const packed = packUniforms(source), pack = packed.pack;
	const text = sh.stage === 1 && nanGuard ? guardOutputs(packed.text) : packed.text;
	shaderModuleCount++;
	const tm0 = performance.now();
	const module = device.createShaderModule({ code: text, label: rec.effect + '::' + rec.program });
	fr.mod += performance.now() - tm0;
	const info = parseWgsl(text);
	let consts = null;
	if (rec.consts) {
		const arr = isNode ? JSON.parse(fs.readFileSync(shaderDir + '/' + sh.hash + '.consts.json', 'utf8')) : sh.fetched.consts;
		const n = Math.max(1, arr.length);
		const data = new Uint32Array(n * 4);
		arr.forEach((v, i) => { data[i * 4] = v >>> 0; });
		consts = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		device.queue.writeBuffer(consts, 0, data);
	}
	const flat = [];
	for (const m of text.matchAll(/@location\((\d+)u?\)\s*@interpolate\(flat[^)]*\)/g)) flat.push(+m[1]);
	const groupBindings = {};
	for (const b of info.bindings) (groupBindings[b.group] || (groupBindings[b.group] = [])).push(b);
	for (const g in groupBindings) groupBindings[g].sort((a, b) => a.binding - b.binding);
	// vid/iid: the shader reads vertex_index / instance_index (doDraw folds the draw's start into the buffer offsets only for those: 6 and 93 of ~4,800 shaders)
	sh.program = { module, info, consts, pack, text, flat, groupBindings, variants: new Map(), bgls: [], label: rec.effect + '::' + rec.program, vid: /\bvertex_index\b/.test(text), iid: /\binstance_index\b/.test(text) };
	return sh.program;
}
const STAGE_NAME = ['vs', 'ps', 'cs'];

// NaN guard: every pixel shader replaces NaN and +-Inf in its colour outputs with 0 just before it returns. On a Chromebook (Intel UHD, Dawn/Vulkan; 2026-10-06 logs: rtstats) the
// deferred lighting buffer (rgba16float) was ~95 % NaN, which shows as white surfaces, while this PC (NVIDIA) has none: some lighting maths that D3D on NVIDIA keeps finite gives NaN
// there, and additive blending then spreads it to the whole pixel. A guarded pass adds 0 instead of poisoning the pixel. The test is on the bits (shader compilers may assume NaN never
// happens and fold x != x away). ?nanguard=0 (WGPU_NO_NANGUARD in Node) turns it off, e.g. for the ?shotrt=1 NaN hunt that names the shader.
const nanGuard = isNode ? !process.env.WGPU_NO_NANGUARD : new URLSearchParams(self.location.search).get('nanguard') !== '0';
function guardOutputs(text) {
	const outs = [...text.matchAll(/var<private>\s+(o\d+)\s*:\s*vec4<f32>\s*;/g)].map((m) => m[1]);
	const at = text.lastIndexOf('@fragment');
	if (!outs.length || at < 0) return text;
	const call = /\n([ \t]*)main_inner\([^;]*\);/.exec(text.slice(at));
	if (!call) return text;
	const pos = at + call.index + call[0].length;
	const fix = outs.map((o) => '\n' + call[1] + o + ' = wasm_finite(' + o + ');').join('');
	return text.slice(0, pos) + fix + text.slice(pos) +
		'\nfn wasm_finite(v : vec4<f32>) -> vec4<f32> {\n  return select(v, vec4<f32>(0.0f), (bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) >= vec4<u32>(0x7f800000u));\n}\n';
}

async function initDevice(msg) {
	if (isNode) {
		const modPath = process.env.WGPU_NODE_MODULE || 'D:/wasm_build/shaders/node/node_modules/webgpu';
		const dawn = require(modPath);
		Object.assign(globalThis, dawn.globals);
		// FXC (the shader compiler of Dawn's D3D12 backend in this npm build; it has no DXC) rejects several translated compute kernels
		// with X3694/X3695 "race condition" errors that come from its optimiser. emit_hlsl_debug_symbols compiles without optimisation
		// (the driver still optimises). Chrome uses DXC where available, so this is a dev-loop workaround only.
		gpu = dawn.create(process.env.WGPU_DAWN_FLAGS ? process.env.WGPU_DAWN_FLAGS.split(',') : ['enable-dawn-features=emit_hlsl_debug_symbols']);
	} else {
		gpu = self.navigator.gpu;
	}
	if (!gpu) throw new Error('no WebGPU');
	adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
	if (!adapter) throw new Error('no WebGPU adapter');
	const want = ['texture-compression-bc', 'texture-compression-bc-sliced-3d', 'depth32float-stencil8', 'float32-filterable', 'indirect-first-instance', 'rg11b10ufloat-renderable', 'bgra8unorm-storage', 'depth-clip-control', 'clip-distances', 'texture-formats-tier1', 'dual-source-blending'];
	const requiredFeatures = want.filter((f) => adapter.features.has(f));
	const limits = {};
	for (const k of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxUniformBufferBindingSize', 'maxTextureDimension2D', 'maxTextureArrayLayers',
		'maxColorAttachmentBytesPerSample', 'maxBindGroups', 'maxStorageBuffersPerShaderStage', 'maxSampledTexturesPerShaderStage', 'maxSamplersPerShaderStage',
		'maxStorageTexturesPerShaderStage', 'maxUniformBuffersPerShaderStage', 'maxVertexBuffers', 'maxVertexAttributes', 'maxBindingsPerBindGroup',
		'maxInterStageShaderVariables', 'maxDynamicUniformBuffersPerPipelineLayout', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupSizeY', 'maxComputeWorkgroupSizeZ', 'maxComputeWorkgroupStorageSize', 'maxComputeWorkgroupsPerDimension'])
		if (adapter.limits[k] !== undefined) limits[k] = adapter.limits[k];
	// WGPU_LIMITS=name=value,... (Node, test aid): request a smaller device, e.g. a Chromebook's (maxInterStageShaderVariables=16)
	if (isNode && process.env.WGPU_LIMITS) for (const kv of process.env.WGPU_LIMITS.split(',')) { const [k, v] = kv.split('='); limits[k] = +v; }
	// ?limits=name:value,... (browser): the same, lowered to a weaker device's limits (never below the WebGPU defaults)
	if (!isNode) for (const kv of (new URLSearchParams(self.location.search).get('limits') || '').split(',').filter(Boolean)) { const [k, v] = kv.split(':'); limits[k] = +v; }
	device = await adapter.requestDevice({ requiredFeatures, requiredLimits: limits });
	device.addEventListener('uncapturederror', (ev) => {
		errorCount++;
		Atomics.add(i32, ringW + 4, 1);
		const msg = ev.error.message;
		const key = msg.replace(/0x[0-9a-f]+|\d+/g, 'N').slice(0, 200);
		const e = errorKinds.get(key);
		if (e) e.n++;
		else { errorKinds.set(key, { n: 1, msg }); if (errorKinds.size <= 40) logLine('validation error: ' + msg.slice(0, 700)); }
	});
	device.lost.then((info) => {
		logLine('device lost: ' + info.reason + ' ' + info.message);
		if (info.reason !== 'destroyed') {
			logLine('device lost after ' + presentCount + ' frames; last frames given to the GPU (oldest first):');
			for (const f of hangRing) logLine('  ' + hangFrameText(f));
			logLine('  now: ' + hangFrameText(hangCur));
			logLine('  pipelines compiling: ' + pipelinesPending + ' (' + aheadInFlight + ' of them ahead, at most ' + AHEAD_MAX + ' at a time; ' + aheadMade + ' compiled ahead so far, ' + (aheadList.length - aheadPos + aheadLater.length) + ' left)');
		}
		if (!isNode && info.reason !== 'destroyed') new BroadcastChannel('game-progress').postMessage({ gpuLost: info.message.split('\n')[0].slice(0, 160) });
	});
	logLine('limits: maxDynamicUniformBuffersPerPipelineLayout=' + device.limits.maxDynamicUniformBuffersPerPipelineLayout + ' maxBindGroups=' + device.limits.maxBindGroups + ' maxUniformBuffersPerShaderStage=' + device.limits.maxUniformBuffersPerShaderStage + ' maxVertexBuffers=' + device.limits.maxVertexBuffers +
		' maxInterStageShaderVariables=' + device.limits.maxInterStageShaderVariables + ' maxSampledTexturesPerShaderStage=' + device.limits.maxSampledTexturesPerShaderStage + ' maxColorAttachmentBytesPerSample=' + device.limits.maxColorAttachmentBytesPerSample);
	logLine('device ready: ' + (adapter.info ? (adapter.info.description || adapter.info.vendor) : 'adapter') + ', features ' + requiredFeatures.join(','));
	if (adapter.info) logLine('adapter: vendor ' + (adapter.info.vendor || '?') + ', architecture ' + (adapter.info.architecture || '?') + ', device ' + (adapter.info.device || '?') + ', description ' + (adapter.info.description || '?') + (adapter.info.isFallbackAdapter ? ', fallback (software)' : ''));
	if (!isNode && adapter.info && /intel/i.test(adapter.info.vendor || '') && !/hpg/i.test(adapter.info.architecture || '') && AHEAD_MAX > 2) { AHEAD_MAX = 2; logLine('Intel integrated graphics: pipelines compiled ahead 2 at a time'); }		// see AHEAD_MAX
	// The page's integrated-graphics hint: Chrome on Windows ignores powerPreference (crbug 369219127), so a laptop with an NVIDIA/AMD card may run the game on its Intel graphics
	if (!isNode && adapter.info) new BroadcastChannel('game-progress').postMessage({ gpuAdapter: { vendor: adapter.info.vendor || '', architecture: adapter.info.architecture || '', description: adapter.info.description || '' } });
	if (msg.canvas) {
		canvas = msg.canvas;
		canvasCtx = canvas.getContext('webgpu');
		canvasFormat = gpu.getPreferredCanvasFormat();
	}
}

// ---- objects ----------------------------------------------------------------------------------------------------------------
// Rough GPU memory of a texture (all mips, all layers, samples), for the exit statistics: block-compressed formats by block size, others by texel size.
function textureBytes(desc) {
	const f = desc.format;
	let texel = 4;
	const block = /^(bc1|bc4|etc2-rgb8|eac-r11)/.test(f) ? 8 : /^(bc|astc|etc2|eac)/.test(f) ? 16 : 0;
	if (!block) texel = /r8|a8/.test(f) && !/rg8|rgba8|bgra8/.test(f) ? 1 : /rg8|r16|depth16/.test(f) ? 2 : /rgba16|rg32/.test(f) ? 8 : /rgba32/.test(f) ? 16 : 4;
	let total = 0;
	for (let m = 0; m < desc.mipLevelCount; m++) {
		const mw = Math.max(1, desc.size.width >> m), mh = Math.max(1, desc.size.height >> m), md = desc.dimension === '3d' ? Math.max(1, desc.size.depthOrArrayLayers >> m) : desc.size.depthOrArrayLayers;
		total += (block ? Math.ceil(mw / 4) * Math.ceil(mh / 4) * block : mw * mh * texel) * md;
	}
	return total * (desc.sampleCount || 1);
}
// Stutter diagnostics: what this worker spent time on since the last present; frames over SPIKE_MS are listed in the 10 s log line with the breakdown
const fr = { idle: 0, pipe: 0, mod: 0, up: 0, upBytes: 0, wait: 0, flush: 0 };
let gpuWaitMs = 0, gpuLatSum = 0, gpuLatN = 0;
// The same fixed integer loop every 10 s (gpu line): its time tells a slow CPU (high everywhere, also on the title screen) from a starved one (high only in play)
function cpuProbe() {
	const t0 = performance.now();
	let h = 0x811c9dc5 | 0;
	for (let i = 0; i < 2000000; i++) h = Math.imul(h ^ i, 16777619);
	cpuProbe.sink = h;
	return performance.now() - t0;
}
setInterval(() => { if (!worldSent) logLine('gpu: CPU probe at the title screen ' + cpuProbe().toFixed(2) + ' ms'); }, 10000);
// ?opstats=1: time per command type (wall time, so PRESENT/FENCE include their waits), logged with the fps line
const opStats = !isNode && new URLSearchParams(self.location.search).get('opstats') === '1';
const opT = new Float64Array(64), opN = new Float64Array(64), OP_NAME = [];
for (const k in OP) OP_NAME[OP[k]] = k;
const rbKinds = new Map();
const drawT = new Float64Array(5), DRAW_PHASE = ['shaders+pipeline', 'bind groups', 'vertex/index buffers', 'viewport/scissor/blend/stencil', 'draw call'];
let gpuWrites = 0;
let bgCreatedOps0 = 0, bgSlowMs = 0;
const bgWhy = new Float64Array(4);		// setBindGroup: VS group offset only / VS group changed / PS offset only / PS group changed
const redN = new Float64Array(64), allN = new Float64Array(64);
// opstats: is this state command a no-op (the values equal the current state)?
function noteRedundant(op, p) {
	let same = false;
	if (op === 18) same = S.shader[u32[p]] === u32[p + 1];
	else if (op === 19) same = S.layout === u32[p];
	else if (op === 20) same = S.topo === u32[p];
	else if (op === 22) same = S.ib.buf === u32[p] && S.ib.fmt === u32[p + 1] && S.ib.offset === u32[p + 2];
	else if (op === 21) { const st = u32[p], c = u32[p + 1]; same = true; for (let i = 0; i < c && st + i < 16; i++) { const v = S.vb[st + i]; if (v.buf !== u32[p + 2 + i * 3] || v.stride !== u32[p + 3 + i * 3] || v.offset !== u32[p + 4 + i * 3]) { same = false; break; } } }
	else if (op === 23) { const st = u32[p], s0 = u32[p + 1], c = u32[p + 2]; same = true; for (let i = 0; i < c && s0 + i < 16; i++) { const v = S.cb[st][s0 + i]; if (v.buf !== u32[p + 3 + i * 3] || v.first !== u32[p + 4 + i * 3] || v.num !== u32[p + 5 + i * 3]) { same = false; break; } } }
	else if (op === 24) { const st = u32[p], s0 = u32[p + 1], c = u32[p + 2]; same = true; for (let i = 0; i < c && s0 + i < 128; i++) if (S.srv[st][s0 + i] !== u32[p + 3 + i]) { same = false; break; } }
	else if (op === 25) { const st = u32[p], s0 = u32[p + 1], c = u32[p + 2]; same = true; for (let i = 0; i < c && s0 + i < 16; i++) if (S.smp[st][s0 + i] !== u32[p + 3 + i]) { same = false; break; } }
	else return;
	allN[op]++; if (same) redN[op]++;
}
const bgPath = new Float64Array(7), BG_PATH = ['hit', 'new constants', 'slow: other resources bound', 'slow: something destroyed', 'slow: proxy', 'slow: first time', '(of the hits: an earlier resource set)'];
const apiN = new Float64Array(8), API_NAME = ['setPipeline', 'setBindGroup', 'setVertexBuffer', 'setIndexBuffer', 'setViewport', 'setScissorRect', 'setBlendConstant', 'setStencilReference'];		// WebGPU render pass calls of doDraw (opstats)
// commands that leave pending clears pending (state changes, creations, buffer uploads, and DRAW, whose ensurePass decides): every other command performs them first
const CLEAR_KEEP = new Uint8Array(64);
for (const k of ['NOP', 'INIT', 'LOG', 'CREATE_TEXTURE', 'CREATE_BUFFER', 'CREATE_SHADER', 'CREATE_LAYOUT', 'CREATE_STATE', 'CREATE_SRV', 'CREATE_UAV', 'SET_SHADER', 'SET_INPUT_LAYOUT',
	'SET_TOPOLOGY', 'SET_VERTEX_BUFFERS', 'SET_INDEX_BUFFER', 'SET_CBUFFERS', 'SET_SRVS', 'SET_SAMPLERS', 'SET_RENDER_TARGETS', 'SET_BLEND', 'SET_DEPTH_STENCIL', 'SET_RASTER',
	'SET_VIEWPORTS', 'SET_SCISSORS', 'CLEAR_RT', 'CLEAR_DS', 'DRAW', 'UPLOAD_BUFFER', 'UPLOAD_BUFFER_NO_OVERWRITE']) if (OP[k] !== undefined) CLEAR_KEEP[OP[k]] = 1;
let passCount = 0, clearPasses = 0;
// ?jsprof=N: this worker samples itself (JS Self-Profiling API, needs the Document-Policy js-profiling header) for 10 s, N s after the world is shown, and logs the functions and
// lines with the most self time. DevTools cannot attach to this nested worker in current Chrome, so this is how its hot spots are found.
const jsProfAt = isNode ? 0 : +(new URLSearchParams(self.location.search).get('jsprof') || 0);
let jsProfStarted = false;
async function jsProfile() {
	if (typeof Profiler === 'undefined') { logLine('jsprof: no Profiler in this worker (Document-Policy: js-profiling missing?)'); return; }
	let prof;
	try { prof = new Profiler({ sampleInterval: 1, maxBufferSize: 200000 }); } catch (e) { logLine('jsprof: ' + e.message); return; }
	await new Promise((r) => setTimeout(r, 10000));
	const tr = await prof.stop();
	const fn = new Map(), ln = new Map();
	let n = 0;
	for (const smp of tr.samples) {
		if (smp.stackId === undefined) { fn.set('(idle/native)', (fn.get('(idle/native)') || 0) + 1); n++; continue; }
		const f = tr.frames[tr.stacks[smp.stackId].frameId];
		const k = (f.name || '(anon)'); fn.set(k, (fn.get(k) || 0) + 1);
		const kl = k + ':' + f.line; ln.set(kl, (ln.get(kl) || 0) + 1); n++;
	}
	logLine('jsprof: ' + n + ' samples (1 ms interval asked, ' + tr.samples.length + ' taken)');
	for (const [k, v] of [...fn].sort((a, b) => b[1] - a[1]).slice(0, 25)) logLine('jsprof fn ' + (v * 100 / n).toFixed(1) + '% ' + k);
	for (const [k, v] of [...ln].sort((a, b) => b[1] - a[1]).slice(0, 30)) logLine('jsprof line ' + (v * 100 / n).toFixed(1) + '% ' + k);
}		// per fps window: waiting for a frame slot the GPU still uses; present submit -> GPU done (fps line)
const SPIKE_MS = 40;
let lastPresentT = 0, spikes = [], spikeCount = 0, frameMax = 0, over25 = 0, frameDts = [];		// frameDts: present-to-present times of the 10 s window (the "frame ms" line)
let pipeMs = 0, pipeCreates = 0, pipeCreates0 = 0, busyMs = 0, idleMs = 0, shaderModuleCount = 0, fpsT0 = 0, fpsCount0 = 0, fpsDraw0 = 0;
let texBytesAlive = 0, texBytesPeak = 0, texCount = 0, bufBytesAlive = 0, bufBytesPeak = 0;

function createTexture(id, dim, w, h, d, mips, arraySize, dxgi, bind, samples) {
	const m = mapFormat(dxgi, bind);
	let usage = GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
	if (bind & BIND_SRV) usage |= GPUTextureUsage.TEXTURE_BINDING;
	if (bind & (BIND_RT | BIND_DS)) usage |= GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
	if (bind & BIND_UAV) usage |= GPUTextureUsage.STORAGE_BINDING;
	if (!(bind & (BIND_SRV | BIND_RT | BIND_DS | BIND_UAV))) usage |= GPUTextureUsage.TEXTURE_BINDING;
	const desc = {
		size: { width: w, height: dim === 1 ? 1 : h, depthOrArrayLayers: dim === 3 ? d : arraySize },
		mipLevelCount: mips, sampleCount: samples, dimension: dim === 3 ? '3d' : (dim === 1 ? '1d' : '2d'),
		format: m.format, usage,
	};
	if (samples > 1) desc.usage &= ~(GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.STORAGE_BINDING);
	if (m.views) desc.viewFormats = m.views.filter((v) => !v.startsWith('bc') || device.features.has('texture-compression-bc'));
	const tex = device.createTexture(desc);
	const bytes = textureBytes(desc);
	texBytesAlive += bytes; texCount++;
	if (texBytesAlive > texBytesPeak) texBytesPeak = texBytesAlive;
	objs.set(id, { kind: 'texture', tex, desc, format: m.format, views: new Map(), a8: !!m.a8, bytes });
}

// Exit report: where the GPU-side memory of the mirror goes (diagnostics for the 4 GB target).
function dumpMemBreakdown() {
	const bufs = [], byFmt = new Map();
	let nBuf = 0, shadow = 0;
	for (const o of objs.values()) {
		if (o.kind === 'buffer') { nBuf++; if (o.shadow) shadow += o.shadow.byteLength; if (o.gpu) bufs.push(o); }
		else if (o.kind === 'texture' && o.bytes) { const k = o.desc.format + (o.desc.dimension === '3d' ? ' 3d' : '') + (o.desc.sampleCount > 1 ? ' msaa' : '') + ((o.desc.usage & GPUTextureUsage.RENDER_ATTACHMENT) ? ' rt' : ''); const e = byFmt.get(k) || [0, 0]; e[0] += o.bytes; e[1]++; byFmt.set(k, e); }
	}
	bufs.sort((a, b) => b.bytes - a.bytes);
	logLine('mem: ' + nBuf + ' buffers (' + bufs.length + ' with GPU storage), constant-buffer shadows ' + (shadow / 1048576 | 0) + ' MB, pipelines ' + pipelineCount + ', uniform ring ' + (ubo.shared.length * FRAME_SLOTS * RING_CHUNK / 1048576 | 0) + ' MB, shader modules ' + shaderModuleCount);
	logLine('mem: biggest buffers: ' + bufs.slice(0, 8).map((o) => (o.bytes / 1048576).toFixed(1) + 'MB bind=' + o.bind.toString(16) + (o.stride ? ' stride=' + o.stride : '')).join(' | '));
	logLine('mem: textures by format: ' + [...byFmt].sort((a, b) => b[1][0] - a[1][0]).slice(0, 10).map(([k, [b, n]]) => k + ' ' + (b / 1048576 | 0) + 'MB x' + n).join(' | '));
}

// ---- buffer arenas ----
// Vertex and index buffers live in a few large shared GPU buffers: a draw then picks its mesh with drawIndexed's firstIndex / baseVertex, and setIndexBuffer / setVertexBuffer
// are only needed when the arena changes (they were ~1 each per draw: ~2,500 of ~7,000 WebGPU calls a frame, each also decoded and validated by the GPU process, the
// bottleneck of a Chromebook). Index buffers are placed when created (4-byte alignment is all firstIndex needs); a vertex buffer stays a buffer of its own until a draw has told
// its stride, and moves at the next present into an arena slot aligned to that stride (relocateQueued: a GPU copy), so (slot offset / stride) is a whole base vertex.
// o.base is the buffer's byte offset in o.gpu (0 for a buffer of its own). Buffers bound as SRV/UAV/constants, indirect arguments and big ones stay separate. ?arenas=0 turns it off.
const useArenas = isNode ? !process.env.WGPU_NO_ARENAS : new URLSearchParams(self.location.search).get('arenas') !== '0';
const ARENA_SIZE = 16 << 20, ARENA_MAX_ALLOC = 2 << 20;
const arenas = [];		// { buf, free: [[offset, length], ...] sorted by offset }
let arenaBytes = 0;
function arenaAlloc(len, align) {
	for (const a of arenas) {
		const fl = a.free;
		for (let i = 0; i < fl.length; i++) {
			const [o, l] = fl[i], start = Math.ceil(o / align) * align, end = start + len;
			if (end > o + l) continue;
			const tail = o + l - end;
			if (start > o && tail) fl.splice(i, 1, [o, start - o], [end, tail]);
			else if (start > o) fl[i] = [o, start - o];
			else if (tail) fl[i] = [end, tail];
			else fl.splice(i, 1);
			return { arena: a, off: start };
		}
	}
	const a = { buf: device.createBuffer({ size: ARENA_SIZE, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }), free: [[0, ARENA_SIZE]] };
	arenas.push(a); arenaBytes += ARENA_SIZE;
	return arenaAlloc(len, align);
}
function arenaFree(a, off, len) {
	const fl = a.free;
	let i = 0;
	while (i < fl.length && fl[i][0] < off) i++;
	fl.splice(i, 0, [off, len]);
	if (i + 1 < fl.length && fl[i][0] + fl[i][1] === fl[i + 1][0]) { fl[i][1] += fl[i + 1][1]; fl.splice(i + 1, 1); }		// merge with the next
	if (i > 0 && fl[i - 1][0] + fl[i - 1][1] === fl[i][0]) { fl[i - 1][1] += fl[i][1]; fl.splice(i, 1); }		// and the previous
}
const relocQ = [], relocOld = [];
function queueReloc(o, stride) {
	o.relocQ = true;
	let al = stride; while (al % 4) al += stride;		// a multiple of the stride and of 4 (vertex buffer offsets)
	o.relocAlign = al;
	relocQ.push(o);
}
function relocateQueued() {
	if (!relocQ.length) return;
	endPass();
	const enc = getEncoder();
	for (const o of relocQ.splice(0)) {
		o.relocQ = false;
		if (objs.get(o.uid) !== o || !o.arenaCand || !o.gpu) continue;
		const a = arenaAlloc(o.bytes, o.relocAlign);
		enc.copyBufferToBuffer(o.gpu, 0, a.arena.buf, a.off, o.bytes);
		relocOld.push(o.gpu);		// destroyed after the submit that copies it (flush)
		o.gpu = a.arena.buf; o.base = a.off; o.arena = a.arena; o.arenaCand = false;
	}
}

function createBuffer(id, size, bind, misc, stride) {
	const o = { kind: 'buffer', uid: id, size, bind, misc, stride, gpu: null, shadow: null, version: 0, base: 0, arena: null, arenaCand: false, relocQ: false };
	if (bind & 4) { o.shadow = new Uint8Array(size); }		// constant buffers live in this shadow and are copied to the uniform ring per draw
	let usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
	if (bind & 1) usage |= GPUBufferUsage.VERTEX;
	if (bind & 2) usage |= GPUBufferUsage.INDEX;
	if (bind & (8 | 0x80)) usage |= GPUBufferUsage.STORAGE;
	if (misc & 0x10) usage |= GPUBufferUsage.INDIRECT;		// D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS
	if ((bind & (1 | 2 | 8 | 0x80)) || (misc & 0x10)) {
		o.bytes = Math.max(4, (size + 3) & ~3);		// the GPU buffer's size (per-draw code reads this: GPUBuffer.size is a native getter, ~5 % of the worker read per draw)
		const arenaOk = useArenas && !(bind & ~3) && !(misc & 0x10) && o.bytes <= ARENA_MAX_ALLOC;		// vertex / index only
		if (arenaOk && bind === 2) {		// an index buffer: into an arena now
			const a = arenaAlloc(o.bytes, 4);
			o.gpu = a.arena.buf; o.base = a.off; o.arena = a.arena;
		} else {
			o.gpu = device.createBuffer({ size: o.bytes, usage });
			o.arenaCand = arenaOk;		// a vertex buffer: moved into an arena once a draw tells its stride
		}
		bufBytesAlive += o.bytes;
		if (bufBytesAlive > bufBytesPeak) bufBytesPeak = bufBytesAlive;
	}
	objs.set(id, o);
}

function uploadBuffer(id, offset, size, dataOff, noOverwrite) {
	const o = objs.get(id);
	if (!o) return;
	if (o.shadow) { o.shadow.set(u8.subarray(dataOff, dataOff + size), offset); o.version++; }		// (a word-copy loop measured slower than set: 0.25-0.45 against 0.22 us an upload)
	if (debugDraw && o.gpu && !o.shadow) { if (!o.dbg) o.dbg = new Uint8Array(o.size); o.dbg.set(u8.subarray(dataOff, dataOff + size), offset); }
	if (o.gpu) {
		if (!noOverwrite && usedInEncoder.has(o)) flush('buffer upload');		// a recorded draw still reads the old contents: D3D semantics need them (not after a no-overwrite map: the app promises those bytes are unused)
		const n = size & ~3;
		if (n) { device.queue.writeBuffer(o.gpu, o.base + offset, u8, dataOff, n); gpuWrites++; hangCur.bufB += n; }
		if (size & 3) {		// tail bytes: merge into a padded 4-byte write
			const tail = new Uint8Array(4); tail.set(u8.subarray(dataOff + n, dataOff + size));
			device.queue.writeBuffer(o.gpu, o.base + offset + n, tail);
		}
	}
}

function uploadTexture(id, mip, slice, x, y, z, w, h, d, bytesPerRow, rowsPerImage, size, dataOff) {
	const o = objs.get(id);
	if (!o) return;
	if (usedInEncoder.has(o)) flush('texture upload');
	markColorDirty(o);
	if (debugDraw || debugPs) { o.uploads = (o.uploads || 0) + 1; o.lastUpload = 'mip' + mip + ' ' + w + 'x' + h + ' bpr' + bytesPerRow + ' first bytes ' + Array.from(u8.subarray(dataOff, dataOff + 8)).join(','); }		// dumpDraw only: a string per upload otherwise
	const three = o.desc.dimension === '3d';
	const origin = { x, y, z: three ? z : slice };
	let data = u8.subarray(dataOff, dataOff + size), bpr = bytesPerRow;
	if (o.a8) {		// expand one byte per texel to (0,0,0,a)
		const out = new Uint8Array(w * h * 4);
		for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) out[(r * w + c) * 4 + 3] = data[r * bytesPerRow + c];
		data = out; bpr = w * 4;
	}
	device.queue.writeTexture({ texture: o.tex, mipLevel: mip, origin }, data,
		{ bytesPerRow: bpr, rowsPerImage }, { width: w, height: h, depthOrArrayLayers: d });
	hangCur.tex++; hangCur.texB += data.length;
	if (data.length > hangCur.maxTex) { hangCur.maxTex = data.length; hangCur.maxTexLabel = o.desc.format + ' ' + w + 'x' + h + 'x' + d + ' mip' + mip; }
}

function createShader(p, n) {
	const id = u32[p], stage = u32[p + 1], hash = u32[p + 3].toString(16).padStart(8, '0') + u32[p + 2].toString(16).padStart(8, '0');
	const nin = u32[p + 4];
	const sig = [];
	for (let i = 0; i < nin; i++) sig.push({ sem: u32[p + 5 + i * 4], idx: u32[p + 6 + i * 4], reg: u32[p + 7 + i * 4], mask: u32[p + 8 + i * 4] });
	const o = { kind: 'shader', stage, hash, sig, program: undefined };
	objs.set(id, o);
	shadersByHash.set(hash, o);
	if (isNode) shadersReady++;		// Node reads the sources from disk when needed
	prefetchShader(o);
}

function createLayout(p) {
	// id, n, then n x [semHash, semIndex, dxgi, slot, offset, slotClass, stepRate]
	const id = u32[p], n = u32[p + 1], els = [];
	for (let i = 0; i < n; i++) {
		const q = p + 2 + i * 7;
		els.push({ sem: u32[q], idx: u32[q + 1], fmt: u32[q + 2], slot: u32[q + 3], offset: u32[q + 4], cls: u32[q + 5], rate: u32[q + 6] });
	}
	objs.set(id, { kind: 'layout', els, slots: layoutSlots(els) });
}
// each vertex buffer slot once, with the step class of its first element (per-draw loops walk this instead of de-duplicating els every time)
function layoutSlots(els) {
	const slots = [];
	let seen = 0;
	for (const e of els) { if (e.slot < 32 && !((seen >>> e.slot) & 1)) { seen |= 1 << e.slot; slots.push({ slot: e.slot, cls: e.cls }); } }
	return slots;
}

function createState(p, n) {
	const id = u32[p], kind = u32[p + 1], words = Array.from(u32.subarray(p + 2, p + n));
	const o = { kind: 'state', skind: kind, words };
	if (kind === 3) o.sampler = makeSampler(words);
	objs.set(id, o);
}

function createUav(p) {
	// id, resKind(0 tex, 1 buf), resId, dxgi, viewDim, a, b, c, flags
	objs.set(u32[p], { kind: 'uav', res: u32[p + 2], isBuf: u32[p + 1] === 1, fmt: u32[p + 3], vdim: u32[p + 4], a: u32[p + 5], b: u32[p + 6], c: u32[p + 7], flags: u32[p + 8], views: new Map() });
}

function createSrv(p) {
	// id, resKind(0 tex, 1 buf), resId, dxgi, viewDim, a, b, c, d
	objs.set(u32[p], { kind: 'srv', res: u32[p + 2], isBuf: u32[p + 1] === 1, fmt: u32[p + 3], vdim: u32[p + 4], a: u32[p + 5], b: u32[p + 6], c: u32[p + 7], d: u32[p + 8], views: new Map() });
}

// ---- pipeline state -----------------------------------------------------------------------------------------------------------
const depthSlots = [new Uint32Array(4), new Uint32Array(4), new Uint32Array(4)];		// see srvIsDepth / prepareDepthProxies
const S = {
	shader: [0, 0, 0], layout: 0, topo: 4,
	vb: Array.from({ length: 16 }, () => ({ buf: 0, stride: 0, offset: 0 })),
	ib: { buf: 0, fmt: 0, offset: 0 },
	cb: [0, 1, 2].map(() => Array.from({ length: 16 }, () => ({ buf: 0, first: 0, num: 0 }))),
	srv: [0, 1, 2].map(() => new Array(128).fill(0)),
	uav: [0, 1, 2].map(() => new Array(8).fill(0)),
	smp: [0, 1, 2].map(() => new Array(16).fill(0)),
	rt: Array.from({ length: 8 }, () => ({ tex: 0, mip: 0, slice: 0, fmt: 0 })), ds: { tex: 0, mip: 0, slice: 0, fmt: 0, flags: 0 },
	blend: { id: 0, factor: [1, 1, 1, 1], mask: 0xffffffff }, dss: { id: 0, ref: 0 }, rs: 0,
	viewports: [], scissors: [],
};
let applied = {};
let pdirty = true, lastPl = null, lastPlPass = null;		// pipeline memo: any command that changes the pipeline key sets pdirty

function resetState() {
	pdirty = true;
	S.shader = [0, 0, 0]; S.layout = 0; S.topo = 4;
	S.vb.forEach((v) => { v.buf = 0; v.stride = 0; v.offset = 0; });
	S.ib = { buf: 0, fmt: 0, offset: 0 };
	for (let s = 0; s < 3; s++) { S.cb[s].forEach((c) => { c.buf = 0; c.first = 0; c.num = 0; }); S.srv[s].fill(0); S.smp[s].fill(0); depthSlots[s].fill(0); }
	S.rt.forEach((r) => { r.tex = 0; r.mip = 0; r.slice = 0; r.fmt = 0; });
	S.ds = { tex: 0, mip: 0, slice: 0, fmt: 0, flags: 0 };
	rtKey = null; bindEpoch[0]++; bindEpoch[1]++; bindEpoch[2]++; gEpoch++;
	S.blend = { id: 0, factor: [1, 1, 1, 1], mask: 0xffffffff }; S.dss = { id: 0, ref: 0 }; S.rs = 0;
	S.viewports = []; S.scissors = [];
	endPass();
}

function viewFormat(dxgi, tex) { return dxgi ? mapFormat(dxgi, 0).format : tex.format; }

function targetView(t, dxgi, mip, slice, dimension) {
	const fmt = viewFormat(dxgi, t);
	const key = fmt + '|' + mip + '|' + slice;
	let v = t.views.get(key);
	if (!v) {
		v = t.tex.createView({ format: fmt, baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: slice, arrayLayerCount: 1, dimension: t.desc.dimension === '3d' ? '3d' : '2d' });
		t.views.set(key, v);
	}
	return { view: v, format: fmt };
}

// ---- uniform ring: constant buffers are copied per draw (D3D11 semantics) and bound with dynamic offsets ----------------------------------
const RING_CHUNK = 8 << 20, UBO_WINDOW = 65536;
// Frames in flight: the uniform ring has one slot per frame; before a slot is reused the GPU must be done with the frame that last used it. Chrome reports completion through the
// wire from the GPU process, so with 3 slots (2 frames in flight) the round trip, not the work, capped the frame rate.
const FRAME_SLOTS = (isNode ? +process.env.WGPU_SLOTS : +(new URLSearchParams(self.location.search).get('slots') || 0)) || 3;
// Chunk k of every frame slot is a RING_CHUNK region of one GPU buffer (`shared[k]`, FRAME_SLOTS regions): slot s's chunk object has the buffer, its id and base s * RING_CHUNK, and keeps
// its own mirror and dirty range. Bind groups name the buffer (and the id is part of their cache key), so one bind group serves every frame slot; with a buffer per slot and chunk each
// set of resources needed a bind group per frame in flight (three times the creations and the cache entries). Dynamic offsets are base + offset.
const ubo = { slots: Array.from({ length: FRAME_SLOTS }, () => []), shared: [], slot: 0, chunk: 0, off: 0, pending: Array(FRAME_SLOTS).fill(null), nextId: 1 };
// returns the offset of `size` bytes in the current ring chunk (from the chunk's base), which it leaves in allocChunk (no result object: this runs for every pack)
let allocChunk = null;
function uniformAlloc(size) {
	size = (size + 255) & ~255;
	let list = ubo.slots[ubo.slot];
	let c = list[ubo.chunk];
	if (!c || ubo.off + size + UBO_WINDOW > RING_CHUNK) {
		if (c) { ubo.chunk++; ubo.off = 0; c = list[ubo.chunk]; }
		if (!c) {
			const sh = ubo.shared[ubo.chunk] || (ubo.shared[ubo.chunk] = { buf: device.createBuffer({ size: RING_CHUNK * FRAME_SLOTS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), id: ubo.nextId++ });
			c = { buf: sh.buf, id: sh.id, base: ubo.slot * RING_CHUNK };
			list[ubo.chunk] = c;
		}
	}
	const off = ubo.off; ubo.off += size;
	allocChunk = c;
	return off;
}
// The per-draw constant copies go into a JS mirror of the ring chunk and reach the GPU with one writeBuffer per chunk at the next flush (a queue.writeBuffer per draw was ~10 %
// of the worker's time at 1,700 draws per frame). Commands only execute at submit, which flush() does after these writes, so the order is the same.
const dirtyChunks = new Set();
// marks [off, off + n) of the chunk's mirror as written and returns the mirror (grown if needed); the caller writes the bytes into it directly
function stageReserve(chunk, off, n) {
	const end = off + n;
	if (!chunk.stage || chunk.stage.length < end) {
		const grown = new Uint8Array(Math.min(RING_CHUNK, Math.max(end, chunk.stage ? chunk.stage.length * 2 : 262144)));
		if (chunk.stage) grown.set(chunk.stage.subarray(0, chunk.top));
		chunk.stage = grown;
		chunk.top = chunk.top || 0;
	}
	if (end > (chunk.top || 0)) chunk.top = end;
	if (chunk.lo === undefined || off < chunk.lo) chunk.lo = off;
	if (end > (chunk.hi || 0)) chunk.hi = end;
	dirtyChunks.add(chunk);
	return chunk.stage;
}
function flushUniforms() {
	for (const c of dirtyChunks) {
		const hi = Math.min(c.stage.length, (c.hi + 3) & ~3);
		device.queue.writeBuffer(c.buf, c.base + c.lo, c.stage, c.lo, hi - c.lo);
		c.lo = undefined; c.hi = 0;
	}
	dirtyChunks.clear();
}
const curObjs = [], curVers = [], curFirsts = [];		// scratch: identity of the constant buffers a program's pack reads right now
function packCopy(prog, stage) {
	const pack = prog.pack;
	if (!pack) return null;
	if (pack.size > UBO_WINDOW) { logOnce('packbig' + prog.label, prog.label + ': constant buffers total ' + pack.size + ' bytes (> 64 KB uniform binding limit)'); return null; }
	const members = pack.members, n = members.length, cbs = S.cb[stage];
	for (let i = 0; i < n; i++) {
		const c = cbs[members[i].binding], o = c.buf ? objs.get(c.buf) : null;
		curObjs[i] = o; curVers[i] = o ? o.version : -1; curFirsts[i] = c.first;
	}
	// the same constants already packed this frame (by this program and stage): reuse that ring allocation. No string keys: the last few packs are compared member by member.
	const ents = prog.packEnts || (prog.packEnts = [[], [], []]), list = ents[stage];
	for (let k = 0; k < list.length; k++) {
		const en = list[k];
		if (en.frame !== ubo.frame) continue;
		let same = true;
		for (let i = 0; i < n; i++) if (en.objs[i] !== curObjs[i] || en.vers[i] !== curVers[i] || en.firsts[i] !== curFirsts[i]) { same = false; break; }
		if (same) return en.alloc;
	}
	// members are contiguous (packUniforms): each is copied straight into the ring mirror, and only the part a constant buffer does not cover is zeroed (D3D reads zeros there)
	const aOff = uniformAlloc(pack.size), aChunk = allocChunk;
	const dst = stageReserve(aChunk, aOff, pack.size);
	for (let i = 0; i < n; i++) {
		const m = members[i], o = curObjs[i], at = aOff + m.offset;
		let len = 0;
		if (o && o.shadow) {
			const from = curFirsts[i] * 16;
			len = Math.min(m.size, o.size - from);
			if (len > 0) {
				// the whole shadow, or one cached view of it: a new subarray per member and draw was garbage
				let src;
				if (from === 0 && len === o.shadow.length) src = o.shadow;
				else if (o.svFrom === from && o.svLen === len) src = o.sv;
				else { src = o.sv = o.shadow.subarray(from, from + len); o.svFrom = from; o.svLen = len; }
				dst.set(src, at);
			} else len = 0;
		}
		if (len < m.size) dst.fill(0, at + len, at + m.size);
	}
	// the oldest entry of this (program, stage) is recycled in place: a pack per draw made ~6 short-lived objects each, which the garbage collector showed up for (~14 % of the worker)
	let en;
	if (list.length >= 6) {
		en = list.shift();
		for (let i = 0; i < n; i++) { en.objs[i] = curObjs[i]; en.vers[i] = curVers[i]; en.firsts[i] = curFirsts[i]; }
		en.alloc.chunk = aChunk; en.alloc.off = aOff; en.alloc.frame = ubo.frame;
	} else en = { frame: 0, objs: curObjs.slice(0, n), vers: curVers.slice(0, n), firsts: curFirsts.slice(0, n), alloc: { chunk: aChunk, off: aOff, frame: ubo.frame } };
	en.frame = ubo.frame;
	list.push(en);
	return en.alloc;
}
ubo.frame = 0;

// ---- dummies for unbound slots ------------------------------------------------------------------------------------------------------------
const dummy = { tex: new Map(), smp: null, cmp: null, buf: null, uni: null };
function dummyTexture(b) {
	const key = b.dim + '|' + b.sample + '|' + (b.ms ? 'ms' : '');
	let v = dummy.tex.get(key);
	if (v) return v;
	const format = b.sample === 'uint' ? 'rgba8uint' : b.sample === 'sint' ? 'rgba8sint' : b.sample === 'depth' ? 'depth32float' : 'rgba8unorm';
	const layers = (b.dim === 'cube' || b.dim === 'cube-array') ? 6 * (b.dim === 'cube-array' ? 1 : 1) : 1;
	const tex = device.createTexture({ size: { width: 1, height: b.dim === '1d' ? 1 : 1, depthOrArrayLayers: b.dim === '3d' ? 1 : layers },
		dimension: b.dim === '3d' ? '3d' : b.dim === '1d' ? '1d' : '2d', format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, sampleCount: b.ms ? 4 : 1 });
	v = tex.createView({ dimension: b.dim });
	dummy.tex.set(key, v);
	return v;
}
function dummySampler(cmp) {
	if (cmp) return dummy.cmp || (dummy.cmp = device.createSampler({ compare: 'always' }));
	return dummy.smp || (dummy.smp = device.createSampler({}));
}
// one per binding: writable storage buffers bound twice in a dispatch are an aliasing error
function dummyBuffer(binding) {
	if (!dummy.bufs) dummy.bufs = new Map();
	let b = dummy.bufs.get(binding);
	if (!b) { b = device.createBuffer({ size: 65536, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dummy.bufs.set(binding, b); }
	return b;
}

function srvView(srv, b) {
	// GPUTextureView of an SRV in the dimension the shader declares
	let t = objs.get(srv.res);
	if (!t || t.kind !== 'texture') return null;
	if (srv.lastView && srv.lastTex === t && srv.lastDim === b.dim && b.sample !== 'depth' && !isDepthTex(t)) return srv.lastView;		// the common case: no string key, no Map
	let proxied = false;
	if (isDepth(t.format) && b.sample !== 'depth') {
		t = depthProxy(t, b.sample === 'uint' ? 'stencil' : 'depth');
		proxied = true; sawProxy = true;
	} else if (!isDepth(t.format) && b.sample === 'depth') {
		t = floatToDepthProxy(t);
		proxied = true; sawProxy = true;
	}
	const key = b.dim + (proxied ? ':p' : '');
	let v = srv.views.get(key);
	if (v && !proxied) { srv.lastView = v; srv.lastTex = t; srv.lastDim = b.dim; return v; }
	if (v && proxied && !t.dirty && v.__proxyTex === t.tex) return v;
	const total = t.desc.mipLevelCount;
	const mipCount = srv.b === 0xffffffff || srv.b === 0 ? total - srv.a : srv.b;
	const layers = t.desc.size.depthOrArrayLayers;
	if ((b.dim === 'cube' && layers - srv.c < 6) || (b.dim === 'cube-array' && layers - srv.c < 6)) {
		logOnce('cubeview' + srv.res, 'cube SRV over a texture with ' + layers + ' layer(s): bound as an empty cube');
		return null;		// the caller binds a dummy cube: creating the view would invalidate the whole command buffer
	}
	const desc = { dimension: b.dim, baseMipLevel: Math.min(srv.a, total - 1), mipLevelCount: Math.max(1, Math.min(mipCount, total - srv.a)) };
	if (b.dim === '2d-array' || b.dim === 'cube' || b.dim === 'cube-array' || b.dim === '2d') {
		const first = srv.c, cnt = (b.dim === 'cube') ? 6 : (b.dim === '2d' ? 1 : (srv.d || layers - first));
		desc.baseArrayLayer = Math.min(first, layers - 1); desc.arrayLayerCount = Math.max(1, Math.min(cnt, layers - first));
	}
	const f = t.format;
	if (srv.fmt && !isDepth(f)) { const mf = mapFormat(srv.fmt, 0).format; if (mf !== f && (f.includes('srgb') !== mf.includes('srgb'))) desc.format = mf; }
	if (isDepth(f) && !proxied) desc.aspect = (srv.fmt === 47 || srv.fmt === 22) ? 'stencil-only' : 'depth-only';
	try { v = t.tex.createView(desc); } catch (e) { logOnce('srvview' + srv.res, 'SRV view failed: ' + e.message); return null; }
	v.__proxyTex = t.tex;
	srv.views.set(key, v);
	if (!proxied) { srv.lastView = v; srv.lastTex = t; srv.lastDim = b.dim; }
	return v;
}

// ---- depth textures sampled as float ----------------------------------------------------------------------------------------------
// D3D11 lets a shader read a depth texture as a float texture (Load / point Sample); WebGPU only binds it as `depth`
// (comparison or textureLoad of texture_depth_2d) and the translated code uses texture_2d<f32>. A proxy r32float (depth) or
// rg8uint (stencil) texture is refreshed by a render pass whenever the depth texture was drawn into since the last read.
// The stencil goes into both channels: D3D11's stencil views (X24_TYPELESS_G8_UINT, X32_TYPELESS_G8X24_UINT) return it in .g, which
// is what the PC shaders read (SHADER_STENCIL_ACCESS_AS_UINT2); with it only in .r every material read as 0 (DEFAULT: e.g. the
// Christmas snow pass whitened peds and vehicles, interiors never read as interior).
let proxyPipelines = {};
function proxyPipeline(kind) {
	if (proxyPipelines[kind]) return proxyPipelines[kind];
	const code = kind === 'depth'
		? `@group(0) @binding(0) var src: texture_depth_2d;
		   @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { var p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3)); return vec4f(p[i], 0, 1); }
		   @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return vec4f(textureLoad(src, vec2i(pos.xy), 0), 0, 0, 1); }`
		: `@group(0) @binding(0) var src: texture_2d<u32>;
		   @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { var p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3)); return vec4f(p[i], 0, 1); }
		   @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4<u32> { let s = textureLoad(src, vec2i(pos.xy), 0).r; return vec4<u32>(s, s, 0u, 1u); }`;
	const module = device.createShaderModule({ code });
	return (proxyPipelines[kind] = device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
		fragment: { module, entryPoint: 'fs', targets: [{ format: kind === 'depth' ? 'r32float' : 'rg8uint' }] } }));
}

let f2dPipeline = null;
function floatToDepthProxy(t) {
	// D3D11 SampleCmp works on any float texture; WebGPU comparison sampling needs a depth texture: keep a depth32float copy
	let px = t.proxy_fdepth;
	if (!px) {
		const d = t.desc;
		const tex = device.createTexture({ size: d.size, mipLevelCount: d.mipLevelCount, sampleCount: 1, dimension: '2d', format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
		px = t.proxy_fdepth = { kind: 'texture', tex, desc: { size: d.size, mipLevelCount: d.mipLevelCount, dimension: '2d', sampleCount: 1 }, format: 'depth32float', views: new Map(), dirty: true };
	}
	if (px.dirty) {
		endPass();
		if (!f2dPipeline) {
			const module = device.createShaderModule({ code: `@group(0) @binding(0) var src: texture_2d<f32>;
				@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { var p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3)); return vec4f(p[i], 0, 1); }
				@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 { return textureLoad(src, vec2i(pos.xy), 0).x; }` });
			f2dPipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [] },
				depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' } });
		}
		const enc = getEncoder(), layers = t.desc.size.depthOrArrayLayers;
		if (!px.passes) {		// the views and bind groups of a refresh never change: made once (three new objects per mip and layer per refresh before)
			px.passes = [];
			for (let mip = 0; mip < t.desc.mipLevelCount; mip++) for (let layer = 0; layer < layers; layer++) {
				const src = t.tex.createView({ dimension: '2d', baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
				const dst = px.tex.createView({ baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
				px.passes.push({ dst, bg: device.createBindGroup({ layout: f2dPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: src }] }) });
			}
		}
		for (const r of px.passes) {
			const p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: r.dst, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 } });
			p.setPipeline(f2dPipeline);
			p.setBindGroup(0, r.bg);
			p.draw(3);
			p.end();
		}
		usedInEncoder.add(t);
		px.dirty = false;
	}
	return px;
}
function markColorDirty(t) { if (t && t.proxy_fdepth) t.proxy_fdepth.dirty = true; }

function depthProxy(t, kind) {
	// returns the proxy texture object of depth texture `t`, refreshed if the depth texture changed since the last refresh
	const key = 'proxy_' + kind;
	let px = t[key];
	if (!px) {
		const d = t.desc;
		const tex = device.createTexture({ size: d.size, mipLevelCount: d.mipLevelCount, sampleCount: 1, dimension: '2d',
			format: kind === 'depth' ? 'r32float' : 'rg8uint', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
		px = t[key] = { kind: 'texture', tex, desc: { size: d.size, mipLevelCount: d.mipLevelCount, dimension: '2d', sampleCount: 1 }, format: tex.format, views: new Map(), dirty: true };
	}
	if (px.dirty) {
		endPass();
		const pl = proxyPipeline(kind), enc = getEncoder();
		const layers = t.desc.size.depthOrArrayLayers;
		if (!px.passes) {		// made once per proxy (see floatToDepthProxy)
			px.passes = [];
			for (let mip = 0; mip < t.desc.mipLevelCount; mip++) for (let layer = 0; layer < layers; layer++) {
				const src = t.tex.createView({ dimension: '2d', baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1, aspect: kind === 'depth' ? 'depth-only' : 'stencil-only' });
				const dst = px.tex.createView({ baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
				px.passes.push({ dst, bg: device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: src }] }) });
			}
		}
		for (const r of px.passes) {
			const p = enc.beginRenderPass({ colorAttachments: [{ view: r.dst, loadOp: 'clear', storeOp: 'store' }] });
			p.setPipeline(pl);
			p.setBindGroup(0, r.bg);
			p.draw(3);
			p.end();
		}
		usedInEncoder.add(t);
		px.dirty = false;
		t['clean_' + kind] = true;
	}
	return px;
}

function markDepthDirty(t) { t.proxy_depth && (t.proxy_depth.dirty = true); t.proxy_stencil && (t.proxy_stencil.dirty = true); }

// ---- pipelines --------------------------------------------------------------------------------------------------------------------
const layoutCache = new Map();
// Pipelines are found by a tuple of small integers (shader hashes and pass formats interned) hashed to a number: building and hashing a string key took ~15 % of the worker,
// since the lookup runs whenever any pipeline state changed (most draws). Buckets hold [tuple, pipeline] pairs; null pipelines (creation failed) are cached too.
const pipelineBuckets = new Map(), pipeTuple = new Int32Array(64), internedHashes = new Map(), internedTails = new Map();
let pipelineCount = 0;
function internHash(o) {
	if (o.hid === undefined) { let h = internedHashes.get(o.hash); if (h === undefined) { h = internedHashes.size + 1; internedHashes.set(o.hash, h); } o.hid = h; }
	return o.hid;
}
function bindGroupLayoutFor(prog, stage, group) {
	const key = prog.label + '|' + stage;
	let bgl = layoutCache.get(key);
	if (!bgl) {
		const entries = prog.info.bindings.filter((b) => b.group === group).map((b) => layoutEntry(b, stage));
		bgl = device.createBindGroupLayout({ entries });
		layoutCache.set(key, bgl);
	}
	return bgl;
}
const emptyBgl = () => emptyBgl.v || (emptyBgl.v = device.createBindGroupLayout({ entries: [] }));

function depthStencilFor(dss, dsFormat, roDepth, roStencil) {
	if (!dsFormat) return undefined;
	const w = dss ? dss.words : null;
	const stencilOn = dsFormat.includes('stencil');
	const d = { format: dsFormat, depthWriteEnabled: false, depthCompare: 'always' };
	if (w) {
		if (w[0]) { d.depthWriteEnabled = w[1] === 1; d.depthCompare = CMP[w[2]] || 'less'; }
		if (stencilOn && w[3]) {
			d.stencilReadMask = w[4] & 0xff; d.stencilWriteMask = (w[4] >> 8) & 0xff;
			d.stencilFront = { failOp: STENCIL_OP[w[5]], depthFailOp: STENCIL_OP[w[6]], passOp: STENCIL_OP[w[7]], compare: CMP[w[8]] };
			d.stencilBack = { failOp: STENCIL_OP[w[9]], depthFailOp: STENCIL_OP[w[10]], passOp: STENCIL_OP[w[11]], compare: CMP[w[12]] };
		}
	}
	if (roDepth) d.depthWriteEnabled = false;
	if (roStencil && d.stencilFront) { d.stencilWriteMask = 0; }
	return d;
}

function blendFor(state, rtIndex) {
	if (!state) return { write: 0xf };
	const w = state.words;		// D3D11_BLEND_DESC: AlphaToCoverage, Independent, RT[8] x 8 words {enable, src, dst, op, srcA, dstA, opA, mask}
	const rt = w[1] ? rtIndex : 0, q = 2 + rt * 8;
	const out = { write: w[q + 7] & 0xf };
	if (w[q]) {
		out.blend = {
			color: { srcFactor: BLEND_FACTOR[w[q + 1]] || 'one', dstFactor: BLEND_FACTOR[w[q + 2]] || 'zero', operation: BLEND_OP[w[q + 3]] || 'add' },
			alpha: { srcFactor: BLEND_FACTOR[w[q + 4]] || 'one', dstFactor: BLEND_FACTOR[w[q + 5]] || 'zero', operation: BLEND_OP[w[q + 6]] || 'add' },
		};
	}
	return out;
}

function vertexFormatBytes(f) {
	if (f.includes('10-10-10-2')) return 4;
	const m = /(\d+)(?:x(\d))?$/.exec(f);
	return m ? (m[1] / 8) * (+m[2] || 1) : 4;
}
const vbAvail = new Array(16).fill(0);		// bytes from the bound offset to the end of the buffer, per vertex slot, for the current draw

function vertexBuffersFor(vs, layout, strides) {
	// D3D input layout elements matched to the vertex shader's input signature by semantic
	const bySlot = new Map(), attrs = [];
	const sigByKey = new Map();
	for (const s of vs.sig) sigByKey.set(s.sem + ':' + s.idx, s);
	for (const e of layout.els) {
		const s = sigByKey.get(e.sem + ':' + e.idx);
		if (!s) continue;		// element the shader does not read
		const f = vertexFormat(e.fmt);
		if (!f) { logOnce('vf' + e.fmt, 'unsupported vertex format DXGI ' + e.fmt); continue; }
		let list = bySlot.get(e.slot);
		if (!list) { list = { attributes: [], step: e.cls === 1 ? 'instance' : 'vertex' }; bySlot.set(e.slot, list); }
		list.attributes.push({ shaderLocation: s.reg, offset: e.offset, format: f[0] });
	}
	const buffers = [];
	for (const [slot, l] of bySlot) {
		while (buffers.length < slot) buffers.push(null);
		buffers[slot] = { arrayStride: strides[slot], stepMode: l.step, attributes: l.attributes };
	}
	return buffers;
}

// WebGPU requires the interpolation of a varying to match between the stages; HLSL only declares `nointerpolation` on the
// pixel shader input. The vertex shader gets a variant with those outputs flat (and, with `remap`, its outputs moved: interStageRemap).
function vertexModule(vsProg, flat, remap) {
	if (!flat.length && !remap) return vsProg.module;
	const key = flat.join(',') + (remap ? '|' + remap.key : '');
	let m = vsProg.variants.get(key);
	if (!m) {
		let text = vsProg.text.replace(/@location\((\d+)u\)(\s*\n\s*\w+\s*:)/g, (all, loc, rest) => flat.includes(+loc) ? '@location(' + loc + 'u) @interpolate(flat)' + rest : all);
		if (remap) { text = remapLocations(text, 'vs', remap.map); remapVariants[0]++; }
		const tm0 = performance.now();
		m = device.createShaderModule({ code: text, label: vsProg.label + ' [flat ' + key + ']' });
		fr.mod += performance.now() - tm0;
		vsProg.variants.set(key, m);
	}
	return m;
}
// WebGPU requires every inter-stage location to be below maxInterStageShaderVariables, and Dawn's Vulkan backend charges the clip distances against it (a Chromebook's
// Intel GPU: 16, so locations up to 14 next to clip distances). The translation keeps the D3D register as the location, so vertex shaders that write o15 next to
// SV_ClipDistance (cables, particles, clouds, the _DOF variants, vehicle parts) failed there with "location (15) that is too large", although they have only a few
// outputs. For such a pair, the outputs at or above the limit move to free low locations, in the vertex shader's output struct and in the pixel shader's inputs.
// null: nothing to move (always on GPUs with higher limits) or no room.
function interStageRemap(vsProg, psProg) {
	const max = (isNode && process.env.WGPU_INTERSTAGE_MAX ? +process.env.WGPU_INTERSTAGE_MAX : device.limits.maxInterStageShaderVariables) || 16;		// WGPU_INTERSTAGE_MAX (Node, test aid): remap below a lower limit
	const lim = /@builtin\(clip_distances\)/.test(vsProg.text) ? max - 1 : max;
	const outs = vsProg.outLocs || (vsProg.outLocs = locationsIn(vsProg.text, 'vs'));
	if (!outs.some((l) => l >= lim)) return null;
	const ins = psProg ? (psProg.inLocs || (psProg.inLocs = locationsIn(psProg.text, 'ps'))) : [];
	const used = new Set(outs.concat(ins).filter((l) => l < lim)), map = new Map();
	let free = 0;
	for (const l of outs) {
		if (l < lim) continue;
		while (used.has(free)) free++;
		if (free >= lim) { logOnce('remap' + vsProg.label, vsProg.label + ': ' + outs.length + ' vertex outputs do not fit below location ' + lim); return null; }
		map.set(l, free); used.add(free);
	}
	return { map, key: [...map].map(([a, b]) => a + '>' + b).join(','), ps: ins.some((l) => map.has(l)) };
}
const remapVariants = [0, 0];		// vertex / pixel shader variants made for interStageRemap (in the "world shown" line)
// The vertex shader's outputs are the struct its main() returns; the pixel shader's inputs are main()'s parameters (the parameter lists contain `@location(Nu)`, so they
// are matched lazily up to ") ->").
const VS_MAIN = /@vertex\s*fn\s+main\s*\([\s\S]*?\)\s*->\s*(\w+)\s*\{/, PS_MAIN = /(@fragment\s*fn\s+main\s*\()([\s\S]*?)(\)\s*->)/;
function vsOutputStruct(text) {
	const m = VS_MAIN.exec(text);
	return m ? new RegExp('(struct\\s+' + m[1] + '\\s*\\{)([^}]*)(\\})') : null;
}
function locationsIn(text, stage) {
	let body = '';
	if (stage === 'vs') { const re = vsOutputStruct(text), m = re && re.exec(text); body = m ? m[2] : ''; }
	else { const m = PS_MAIN.exec(text); body = m ? m[2] : ''; }
	return [...body.matchAll(/@location\((\d+)u?\)/g)].map((x) => +x[1]);
}
function remapLocations(text, stage, map) {
	const swap = (s) => s.replace(/@location\((\d+)(u?)\)/g, (all, n, u) => map.has(+n) ? '@location(' + map.get(+n) + u + ')' : all);
	const re = stage === 'vs' ? vsOutputStruct(text) : PS_MAIN;
	return re ? text.replace(re, (all, a, body, c) => a + swap(body) + c) : text;
}
// the pixel shader module for a pipeline: its alpha-to-coverage variant and/or the inputs moved by interStageRemap
function pixelModule(psProg, a2c, remap) {
	if (!remap || !remap.ps) return a2c ? (a2cModule(psProg) || psProg.module) : psProg.module;
	const key = 'remap|' + remap.key + (a2c ? '|a2c' : '');
	let m = psProg.variants.get(key);
	if (!m) {
		let text = psProg.text;
		if (a2c) text = text.replace(/(\n\s*main_inner\([^;]*\);)/, '$1\n  if (o0.w < 0.5f) { discard; }');
		text = remapLocations(text, 'ps', remap.map); remapVariants[1]++;
		m = device.createShaderModule({ code: text, label: psProg.label + ' [' + key + ']' });
		psProg.variants.set(key, m);
	}
	return m;
}

function getPipeline(vsObj, psObj, vsProg, psProg, layout, rtInfo, dsFormat) {
	const passInfoNow = passInfo;
	const topo = TOPOLOGY[S.topo] || TOPOLOGY[4];
	const stripFmt = topo[1] && S.ib.buf ? (S.ib.fmt === 57 ? 'uint16' : 'uint32') : undefined;
	// key: only what the pipeline depends on, built without intermediate arrays (this runs whenever any pipeline state changed, i.e. for most draws)
	const T = pipeTuple;
	let n = 0;
	T[n++] = internHash(vsObj); T[n++] = psObj ? internHash(psObj) : 0; T[n++] = S.layout;
	const lslots = layout.slots;
	for (let k = 0; k < lslots.length; k++) {
		const v = S.vb[lslots[k].slot], o = v.buf ? objs.get(v.buf) : null;
		T[n++] = o && o.gpu ? v.stride : 0;
	}
	if (!passInfoNow.tailId) {
		const tail = rtInfo.map((r) => r ? r.format : '-').join(',') + '|' + (dsFormat || '-') + '|' + rtInfo.samples + '|' + (passInfoNow.roDepth ? 'rd' : '') + (passInfoNow.roStencil ? 'rs' : '');
		let id = internedTails.get(tail);
		if (id === undefined) { id = internedTails.size + 1; internedTails.set(tail, id); }
		passInfoNow.tailId = id;
	}
	T[n++] = S.topo; T[n++] = stripFmt === 'uint16' ? 1 : stripFmt ? 2 : 0; T[n++] = S.blend.id; T[n++] = S.dss.id; T[n++] = S.rs; T[n++] = passInfoNow.tailId;
	let h = n * 0x9e3779b1;
	for (let i = 0; i < n; i++) { h = Math.imul(h ^ T[i], 0x85ebca6b); h ^= h >>> 13; }
	h &= 0x3fffffff;		// a small integer (Smi): a full 32-bit key would be a heap number, allocated and hashed as a double on every lookup
	let bucket = pipelineBuckets.get(h);
	if (bucket) {
		for (let b = 0; b < bucket.length; b += 2) {
			const t = bucket[b];
			if (t.length !== n) continue;
			let i = 0;
			while (i < n && t[i] === T[i]) i++;
			if (i === n) return bucket[b + 1];
		}
	} else pipelineBuckets.set(h, bucket = []);
	// not seen with these state objects: by content (an identical pipeline made for other state objects, or compiled ahead from a recipe: no draw is skipped for it)
	const strides = S.vb.map((v) => (v.buf && objs.get(v.buf) && objs.get(v.buf).gpu) ? v.stride : 0);
	const blendState = S.blend.id ? objs.get(S.blend.id) : null;
	const dss = S.dss.id ? objs.get(S.dss.id) : null;
	const rs = S.rs ? objs.get(S.rs) : null;
	const rc = pipelineRecipe(vsObj, psObj, layout, strides, S.topo, stripFmt, blendState, dss, rs, rtInfo, dsFormat, passInfoNow.roDepth, passInfoNow.roStencil);
	const key = recipeKey(rc);
	let c = contentPipelines.get(key);
	if (c) {
		if (c.ahead) { c.ahead = false; aheadUsed++; }
		if (c.p !== undefined) { bucket.push(T.slice(0, n), c.p); return c.p; }
		bucket.push(T.slice(0, n), PIPELINE_PENDING);
		c.waiters.push(bucket, bucket.length - 1);
		return PIPELINE_PENDING;
	}
	recordRecipe(rc, key);
	const { desc, vbReq } = pipelineDescFor(vsObj, psObj, vsProg, psProg, layout, strides, S.topo, stripFmt, blendState, dss, rs, rtInfo, dsFormat, passInfoNow.roDepth, passInfoNow.roStencil);
	contentPipelines.set(key, c = { p: undefined, waiters: [], ahead: false });
	pipeCreates++;
	if (asyncPipelines) {
		// Compiled off the GPU process's command thread: a synchronous createRenderPipeline makes everything submitted after it wait for the shader compile (tens of ms per
		// pipeline, hundreds of new pipelines when a new area streams in: the hitches). Draws needing it are skipped until it is ready (a new object appears a frame or two later).
		bucket.push(T.slice(0, n), PIPELINE_PENDING);
		c.waiters.push(bucket, bucket.length - 1);
		compileAsync(c, desc, vbReq);
		return PIPELINE_PENDING;
	}
	const pl = compileSync(c, desc, vbReq);
	bucket.push(T.slice(0, n), pl);
	return pl;
}
// ONE-SHOT TARGETS. A draw whose pipeline is still compiling is skipped and simply appears a frame or two later, which is right for the scene. It is wrong for a render target that is composed
// once and then used as a texture: the head blend of the Character Creator renders the two parents' skin into a 512 / 256 px target, compresses it through small RGBA16 targets into the ped's
// BC1 head texture and never draws again until the heritage changes. Its draws came first on a fresh page, while their pipelines were compiling: every skipped draw left the target black
// (measured: 0 of 1,048,576 bytes non-zero after the composite), so the head stayed black until the player changed the heritage. For such targets (128..512 px colour-only
// BGRA8, or RGBA16 unorm) the pipeline is compiled synchronously, once per recipe, instead of skipping. The mugshot board of the creator is the same case: a Scaleform movie drawn into a 512 x 256 BGRA8 target
// whose draws were skipped (found by logging the first skipped draw per target), so it was black; the rule therefore takes any colour-only BGRA8 target of 128..512 x 64..512 px, not just squares.
const oneShotPipes = new Map();
function oneShotTarget() {
	const r = passInfo.rtInfo && passInfo.rtInfo[0];
	if (!r || passInfo.dsFormat) return false;
	if (r.format === 'rgba16unorm') return true;
	return r.format === 'bgra8unorm' && passInfo.width <= 512 && passInfo.height <= 512 && passInfo.width >= 128 && passInfo.height >= 64;
}
function oneShotPipeline(vsObj, psObj, vsProg, psProg, layout) {
	if (!oneShotTarget()) return null;
	const rtInfo = passInfo.rtInfo, topo = TOPOLOGY[S.topo] || TOPOLOGY[4];
	const stripFmt = topo[1] && S.ib.buf ? (S.ib.fmt === 57 ? 'uint16' : 'uint32') : undefined;
	const strides = S.vb.map((v) => (v.buf && objs.get(v.buf) && objs.get(v.buf).gpu) ? v.stride : 0);
	const blendState = S.blend.id ? objs.get(S.blend.id) : null, dss = S.dss.id ? objs.get(S.dss.id) : null, rs = S.rs ? objs.get(S.rs) : null;
	const key = recipeKey(pipelineRecipe(vsObj, psObj, layout, strides, S.topo, stripFmt, blendState, dss, rs, rtInfo, passInfo.dsFormat, passInfo.roDepth, passInfo.roStencil));
	let pl = oneShotPipes.get(key);
	if (pl === undefined) {
		const { desc, vbReq } = pipelineDescFor(vsObj, psObj, vsProg, psProg, layout, strides, S.topo, stripFmt, blendState, dss, rs, rtInfo, passInfo.dsFormat, passInfo.roDepth, passInfo.roStencil);
		pl = compileSync({ p: undefined, waiters: [] }, desc, vbReq);
		oneShotPipes.set(key, pl);
		logOnce('oneshot' + key, 'one-shot target ' + passInfo.width + 'x' + passInfo.height + ' ' + rtInfo[0].format + ': pipeline ' + desc.label + ' compiled synchronously');
	}
	return pl;
}
// The render pipeline for these shaders and states (shared by draws and the compile-ahead queue): { desc, vbReq }.
function pipelineDescFor(vsObj, psObj, vsProg, psProg, layout, strides, topoIdx, stripFmt, blendState, dss, rs, rtInfo, dsFormat, roDepth, roStencil) {
	const bgl0 = vsProg.info.bindings.some((b) => b.group === 0) ? bindGroupLayoutFor(vsProg, 0, 0) : emptyBgl();
	const bgl1 = psProg ? (psProg.info.bindings.some((b) => b.group === 1) ? bindGroupLayoutFor(psProg, 1, 1) : emptyBgl()) : emptyBgl();
	const dynCount = (vsProg.info.bindings.filter((b) => b.kind === 'uniform' && b.binding !== 15 && b.group === 0).length) + (psProg ? psProg.info.bindings.filter((b) => b.kind === 'uniform' && b.binding !== 15 && b.group === 1).length : 0);
	if (dynCount > (device.limits.maxDynamicUniformBuffersPerPipelineLayout || 8)) logOnce('dyn' + vsProg.label + psProg, 'pipeline ' + vsProg.label + ' + ' + (psProg ? psProg.label : '-') + ' needs ' + dynCount + ' dynamic uniform buffers (limit ' + device.limits.maxDynamicUniformBuffersPerPipelineLayout + ')');
	const remap = interStageRemap(vsProg, psProg);		// null unless a vertex output is at or above the device's inter-stage limit
	const desc = {
		layout: device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] }),
		vertex: { module: vertexModule(vsProg, psProg ? psProg.flat : [], remap), entryPoint: 'main', buffers: vertexBuffersFor(vsObj, layout, strides) },
		primitive: { topology: (TOPOLOGY[topoIdx] || TOPOLOGY[4])[0] },
		label: vsProg.label + ' + ' + (psProg ? psProg.label : '-'),
	};
	if (stripFmt) desc.primitive.stripIndexFormat = stripFmt;
	if (rs) {
		const w = rs.words;		// FillMode, CullMode, FrontCCW, DepthBias, DepthBiasClamp, SlopeScaledDepthBias, DepthClip, Scissor, MS, AA line
		if (w[0] === 2) noteApprox('wireframe fill', desc.label);
		if (w[6] === 0) noteApprox('DepthClipEnable=false', desc.label);
		desc.primitive.cullMode = w[1] === 2 ? 'front' : w[1] === 3 ? 'back' : 'none';
		desc.primitive.frontFace = w[2] ? 'ccw' : 'cw';
	} else { desc.primitive.cullMode = 'back'; desc.primitive.frontFace = 'cw'; }
	const ds = depthStencilFor(dss, dsFormat, roDepth, roStencil);
	if (ds) {
		if (rs) { ds.depthBias = rs.words[3] | 0; ds.depthBiasSlopeScale = wf(rs.words[5]); ds.depthBiasClamp = wf(rs.words[4]); }
		desc.depthStencil = ds;
	}
	if (psProg) {
		// the targets must match the pass attachments slot by slot; slots the shader does not write get a zero write mask
		const targets = [];
		for (let i = 0; i < rtInfo.length; i++) {
			const r = rtInfo[i];
			if (!r) { targets.push(null); continue; }
			if (!psProg.info.outputs.includes(i)) { targets.push({ format: r.format, writeMask: 0 }); continue; }
			const b = blendFor(blendState, i);
			targets.push({ format: r.format, writeMask: b.write, ...(b.blend ? { blend: b.blend } : {}) });
		}
		const missing = psProg.info.outputs.filter((l) => !rtInfo[l]);
		if (missing.length) logOnce('psout' + psProg.label, psProg.label + ' writes colour output(s) ' + missing.join(',') + ' with no render target bound');
		// D3D11 alpha-to-coverage on a single-sample target turns the alpha of target 0 into a coverage of 0 or 1 (alpha >= 0.5): the foliage (grass) shaders
		// rely on it instead of clip(). WebGPU only honours the flag with MSAA, so the module gets an explicit alpha test.
		const a2c = !!(blendState && blendState.words[0]) && rtInfo.samples <= 1 && psProg.info.outputs.includes(0);
		desc.fragment = { module: pixelModule(psProg, a2c, remap), entryPoint: 'main', targets };
	} else if (rtInfo.length) {
		desc.fragment = undefined;
	}
	if (blendState && blendState.words[0] && rtInfo.samples <= 1) noteApprox('alpha-to-coverage without MSAA', desc.label);
	if (blendState) for (let rt = 0; rt < 8; rt++) { const q = 2 + rt * 8; if (blendState.words[q] && [1, 2, 4, 5, 6].some((o) => [16, 17, 18, 19].includes(blendState.words[q + o]))) noteApprox('dual-source blend', desc.label); }
	if (rtInfo.samples > 1) desc.multisample = { count: rtInfo.samples, alphaToCoverageEnabled: !!(blendState && blendState.words[0]) };
	// what each vertex buffer slot must hold for n elements: (n - 1) * stride + last (doDraw clamps the counts to it)
	const vbReq = [];
	desc.vertex.buffers.forEach((b, slot) => { if (b) vbReq.push({ slot, instance: b.stepMode === 'instance', stride: b.arrayStride, last: b.attributes.reduce((m, a) => Math.max(m, a.offset + vertexFormatBytes(a.format)), 0) }); });
	return { desc, vbReq };
}
function compileSync(c, desc, vbReq) {
	let pl;
	try {
		const pt0 = performance.now();
		pl = device.createRenderPipeline(desc);
		pipeMs += performance.now() - pt0; fr.pipe += performance.now() - pt0;
		pl.vbReq = vbReq;
	} catch (e) {
		logLine('pipeline failed (' + desc.label + '): ' + e.message);
		pl = null;
	}
	pipelineCount++;
	c.p = pl;
	return pl;
}
function compileAsync(c, desc, vbReq, onDone) {
	pipelinesPending++;
	const settle = (p) => {
		c.p = p;
		for (let i = 0; i < c.waiters.length; i += 2) c.waiters[i][c.waiters[i + 1]] = p;
		c.waiters = null;
		pipelinesPending--; pipelineCount++;
		if (onDone) onDone();
	};
	device.createRenderPipelineAsync(desc).then((p) => { p.vbReq = vbReq; settle(p); }, (e) => { logLine('pipeline failed (' + desc.label + '): ' + (e && e.message)); settle(null); });
}
// Browser: pipelines compile asynchronously (?syncpipelines=1: synchronously, as Node does by default for deterministic headless runs and screenshots; WGPU_ASYNC_PIPELINES=1
// makes Node compile them asynchronously too, to measure the draws skipped meanwhile)
const asyncPipelines = isNode ? !!process.env.WGPU_ASYNC_PIPELINES : !new URLSearchParams(self.location.search).get('syncpipelines') && typeof GPUDevice !== 'undefined' && !!GPUDevice.prototype.createRenderPipelineAsync;
const PIPELINE_PENDING = { pending: true };
let pipelinesPending = 0, pendingSkips = 0, pendingSkips0 = 0;

// ---- pipelines by content, compiled ahead -------------------------------------------------------------------------------------------
// A draw that needs a pipeline nobody compiled yet is skipped until its asynchronous compile finishes. On a slow GPU process (a 4-core Chromebook: ~250 pipelines for
// the first view of the world took seconds, 28,000 draws skipped in one second) that shows as holes (white) in the picture. So every pipeline is also known by its
// recipe: shader hashes, input layout, strides, topology, the blend/depth/raster state words, target formats; recipes seen are kept per browser (IndexedDB, no
// network) and, as a seed, in /shaders/pipelines.json (Node recordings, phase3/pipeline_seed.py). While the game loads, the recipes whose shaders have arrived are
// compiled ahead, a few at a time; a draw whose pipeline has the same recipe then uses it at once.
const contentPipelines = new Map();		// recipeKey -> { p: GPURenderPipeline | null (failed) | undefined (compiling), waiters: [bucket, index, ...], ahead: compiled ahead and not used yet }
const shadersByHash = new Map();		// DXBC hash -> shader object (createShader)
let shadersReady = 0;		// shader objects whose sources are here (browser: fetched): unready recipes are retried when this grows
let aheadMade = 0, aheadUsed = 0, aheadInFlight = 0;
let aheadList = [], aheadPos = 0, aheadLater = [], aheadReadyAtPass = -1;
let AHEAD_MAX = isNode ? 1 : Math.max(2, Math.min(8, (self.navigator.hardwareConcurrency || 4) - 1));		// compiles in flight at once (the GPU process compiles them on its threads)
// Intel integrated graphics: 2 at a time (set at device creation). One player's Intel gen-12lp PC was reset by Windows (DXGI_ERROR_DEVICE_HUNG) 3 times of 4 while loading, with
// the GPU nearly idle (1-12 draws a frame) and 8 pipelines compiling ahead (2026-11-18); a test, not a known cause: the lost-device report says what was compiling.
function pipelineRecipe(vsObj, psObj, layout, strides, topoIdx, stripFmt, blendState, dss, rs, rtInfo, dsFormat, roDepth, roStencil) {
	return {
		vs: vsObj.hash, ps: psObj ? psObj.hash : '',
		el: layout.els.map((e) => [e.sem, e.idx, e.fmt, e.slot, e.offset, e.cls, e.rate]), st: layout.slots.map((s) => strides[s.slot] || 0),
		tp: topoIdx, sf: stripFmt || '', b: blendState ? blendState.words : null, d: dss ? dss.words : null, r: rs ? rs.words : null,
		rt: rtInfo.map((x) => x ? x.format : null), n: rtInfo.samples, ds: dsFormat || '', ro: (roDepth ? 1 : 0) | (roStencil ? 2 : 0),
	};
}
function recipeKey(rc) {
	return JSON.stringify([rc.vs, rc.ps, rc.el, rc.st, rc.tp, rc.sf, rc.b, rc.d, rc.r, rc.rt, rc.n, rc.ds, rc.ro]);
}
// 'done' (compiling, compiled or not compilable) or 'later' (a shader is not here yet)
function compileAhead(rc, key) {
	if (contentPipelines.has(key)) return 'done';
	const vsObj = shadersByHash.get(rc.vs), psObj = rc.ps ? shadersByHash.get(rc.ps) : null;
	if (!vsObj || (rc.ps && !psObj)) return 'later';
	if (!isNode && (vsObj.fetched === undefined || (psObj && psObj.fetched === undefined))) return 'later';		// shaderProgram must not run before the fetch: it would cache a failure
	const vsProg = shaderProgram(vsObj), psProg = psObj ? shaderProgram(psObj) : null;
	if (!vsProg || (psObj && !psProg)) return 'done';
	const els = rc.el.map(([sem, idx, fmt, slot, offset, cls, rate]) => ({ sem, idx, fmt, slot, offset, cls, rate }));
	const layout = { kind: 'layout', els, slots: layoutSlots(els) };
	const strides = new Array(16).fill(0);
	layout.slots.forEach((s, i) => { strides[s.slot] = rc.st[i] || 0; });
	const rtInfo = rc.rt.map((f) => f ? { format: f } : null);
	rtInfo.samples = rc.n;
	const { desc, vbReq } = pipelineDescFor(vsObj, psObj, vsProg, psProg, layout, strides, rc.tp, rc.sf || undefined, rc.b ? { words: rc.b } : null, rc.d ? { words: rc.d } : null, rc.r ? { words: rc.r } : null,
		rtInfo, rc.ds || null, (rc.ro & 1) !== 0, (rc.ro & 2) !== 0);
	const c = { p: undefined, waiters: [], ahead: true };
	contentPipelines.set(key, c);
	aheadMade++;
	if (asyncPipelines) { aheadInFlight++; compileAsync(c, desc, vbReq, () => { aheadInFlight--; }); }
	else compileSync(c, desc, vbReq);
	return 'done';
}
// Runs while the worker is idle and at every present: at most ~3 ms per call; a pass over the list ends when it is empty or the unready ones wait for new shaders.
function aheadStep() {
	if (aheadPos >= aheadList.length && !aheadLater.length) return;
	const t0 = performance.now();
	while (aheadInFlight < AHEAD_MAX && performance.now() - t0 < 3) {
		if (aheadPos >= aheadList.length) {
			if (!aheadLater.length || aheadReadyAtPass === shadersReady) break;
			aheadReadyAtPass = shadersReady; aheadList = aheadLater; aheadLater = []; aheadPos = 0;
		}
		const it = aheadList[aheadPos++];
		if (compileAhead(it[0], it[1]) === 'later') aheadLater.push(it);
	}
}
// Recipes: this browser's (IndexedDB 'gta-pipelines', newest session's new ones appended, at most RECIPES_MAX) first, then the seed's. Node: WGPU_PIPELINE_SEED=<json>
// (a seed file) and WGPU_RECORD_PIPELINES=<jsonl> (appends every new recipe of the run, for pipeline_seed.py).
const RECIPES_MAX = 6000;
let recipesKnown = new Set(), recipesNew = [], recipesSaved = 0, recipesSaveT = 0;
function recordRecipe(rc, key) {
	if (recipesKnown.has(key)) return;
	recipesKnown.add(key);
	if (isNode) { if (process.env.WGPU_RECORD_PIPELINES) require('fs').appendFileSync(process.env.WGPU_RECORD_PIPELINES, JSON.stringify(rc) + '\n'); return; }
	recipesNew.push(rc);
}
function idbOpen() {
	return new Promise((res, rej) => { const r = indexedDB.open('gta-pipelines', 1); r.onupgradeneeded = () => r.result.createObjectStore('recipes'); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
}
async function idbList(db) {
	return new Promise((res) => { const r = db.transaction('recipes').objectStore('recipes').get('list'); r.onsuccess = () => res(Array.isArray(r.result) ? r.result : []); r.onerror = () => res([]); });
}
async function loadRecipes() {
	let local = [], seed = [];
	if (isNode) {
		if (process.env.WGPU_PIPELINE_SEED) seed = JSON.parse(require('fs').readFileSync(process.env.WGPU_PIPELINE_SEED, 'utf8'));
	} else {
		try { local = await idbList(await idbOpen()); } catch (e) { logLine('pipeline recipes: no IndexedDB (' + (e && e.message) + ')'); }
		try { const r = await fetch(shaderUrl + (new URLSearchParams(self.location.search).get('low') === '1' ? '/pipelines_low.json' : '/pipelines.json')); if (r.ok) seed = await r.json(); } catch (e) { /* no seed */ }		// the page's low-memory profile has its own (no shadow pipelines)
	}
	// The low-memory profile compiles nothing ahead: every pipeline costs memory in the GPU process (shader translations, driver state) and here, and the seed plus this browser's
	// saved list (up to RECIPES_MAX) are far more than a session draws with. Measured (2026-10-26, Chrome, ?low=1, 4 minutes): GPU process 1.25-1.35 GB -> 0.87 GB, renderer 2.55 -> 2.25 GB;
	// the cost is a few more draws skipped for a frame while their pipeline compiles (title screen 3.8 -> 4.0 s).
	const lowProfile = !isNode && new URLSearchParams(self.location.search).get('low') === '1';
	for (const rc of local.concat(seed)) {
		const key = recipeKey(rc);
		if (recipesKnown.has(key)) continue;
		recipesKnown.add(key);
		if (!lowProfile) aheadList.push([rc, key]);
	}
	recipesSaved = local.length;
	logLine('pipeline recipes: ' + local.length + ' from this browser, ' + seed.length + ' in the seed, ' + aheadList.length + ' to compile ahead (' + AHEAD_MAX + ' at a time)');
}
// The new recipes of this session go to IndexedDB every 20 s (a tab can be closed at any time).
async function saveRecipes() {
	if (isNode || !recipesNew.length) return;
	const add = recipesNew.splice(0);
	try {
		const db = await idbOpen();
		const list = (await idbList(db)).concat(add);
		if (list.length > RECIPES_MAX) list.splice(0, list.length - RECIPES_MAX);
		await new Promise((res, rej) => { const t = db.transaction('recipes', 'readwrite'); t.objectStore('recipes').put(list, 'list'); t.oncomplete = res; t.onerror = () => rej(t.error); });
		recipesSaved = list.length;
	} catch (e) { logOnce('idbsave', 'pipeline recipes not saved: ' + (e && e.message)); }
}

// ---- render pass + draw -----------------------------------------------------------------------------------------------------------
let rtKey = null;		// the render-target part of the pass key: rebuilt only after SET_RENDER_TARGETS / a state reset
function ensurePass() {
	const key = rtKey || (rtKey = S.rt.map((r) => r.tex + ':' + r.mip + ':' + r.slice + ':' + r.fmt).join(',') + '/' + S.ds.tex + ':' + S.ds.mip + ':' + S.ds.slice + ':' + S.ds.fmt + ':' + S.ds.flags);
	if (pass && key === passKey) return true;
	endPass();
	const colorAttachments = [], rtInfo = [];
	let samples = 1, any = false, passW = 1, passH = 1;
	for (let i = 0; i < 8; i++) {
		const r = S.rt[i];
		const t = r.tex ? objs.get(r.tex) : null;
		if (!t) { colorAttachments.push(null); rtInfo.push(null); continue; }
		const v = targetView(t, r.fmt, r.mip, r.slice);
		const att = { view: v.view, loadOp: 'load', storeOp: 'store' };
		if (pendingClears.length) {
			const ci = pendingClearOf(r.tex, r.mip, r.slice, false);
			if (ci >= 0) {
				const c = pendingClears[ci], cv = c.value;
				// the clear's values mean the same in this view (its own format, or 0 / 1, which sRGB and linear views store alike)
				if (v.format === t.format || [cv.r, cv.g, cv.b, cv.a].every((x) => x === 0 || x === 1)) { att.loadOp = 'clear'; att.clearValue = cv; pendingClears.splice(ci, 1); }
			}
		}
		colorAttachments.push(att);
		markColorDirty(t);
		rtInfo.push({ format: v.format });
		samples = t.desc.sampleCount; any = true; passW = Math.max(1, t.desc.size.width >> r.mip); passH = Math.max(1, t.desc.size.height >> r.mip);
		usedInEncoder.add(t);
	}
	while (colorAttachments.length && colorAttachments[colorAttachments.length - 1] === null) { colorAttachments.pop(); rtInfo.pop(); }
	const desc = { colorAttachments };
	if (occlusion.set) desc.occlusionQuerySet = occlusion.set;
	let dsFormat = null;
	const dt = S.ds.tex ? objs.get(S.ds.tex) : null;
	if (dt) {
		const v = targetView(dt, 0, S.ds.mip, S.ds.slice);
		const att = { view: v.view };
		const roDepth = (S.ds.flags & 1) !== 0, roStencil = (S.ds.flags & 2) !== 0;
		if (roDepth) att.depthReadOnly = true; else { att.depthLoadOp = 'load'; att.depthStoreOp = 'store'; }
		if (hasStencil(dt.format)) { if (roStencil) att.stencilReadOnly = true; else { att.stencilLoadOp = 'load'; att.stencilStoreOp = 'store'; } }
		if (pendingClears.length) {
			const ci = pendingClearOf(S.ds.tex, S.ds.mip, S.ds.slice, true);
			if (ci >= 0) {
				const c = pendingClears[ci], st = hasStencil(dt.format);
				// foldable when every aspect the clear touches is written by this pass (a read-only aspect cannot take a clear)
				if (!((c.flags & 1) && roDepth) && !((c.flags & 2) && st && roStencil)) {
					if (c.flags & 1) { att.depthLoadOp = 'clear'; att.depthClearValue = c.depth; }
					if ((c.flags & 2) && st) { att.stencilLoadOp = 'clear'; att.stencilClearValue = c.stencil; }
					pendingClears.splice(ci, 1);
				}
			}
		}
		if (!roDepth && !roStencil) markDepthDirty(dt);
		desc.depthStencilAttachment = att; dsFormat = dt.format; samples = dt.desc.sampleCount; any = true;
		if (!S.rt.some((r) => r.tex)) { passW = Math.max(1, dt.desc.size.width >> S.ds.mip); passH = Math.max(1, dt.desc.size.height >> S.ds.mip); }
		usedInEncoder.add(dt);
	}
	if (!any) return false;
	flushPendingClears();		// the clears this pass did not take (other targets, which this draw may read) are done first, as passes of their own
	rtInfo.samples = samples;
	passKey = key;
	pdirty = true;
	pass = getEncoder().beginRenderPass(desc);
	passCount++;
	beginOcclusionInPass();
	passInfo = { rtInfo, dsFormat, colorCount: colorAttachments.length, roDepth: !!dt && (S.ds.flags & 1) !== 0, roStencil: !!dt && (S.ds.flags & 2) !== 0, width: passW, height: passH };
	applied = {};
	passSt = newPassSt();
	return true;
}
let passInfo = null;

// refresh depth-as-float proxies before the render pass starts (a refresh is a pass of its own)
// Slots (per stage, 128 bits) whose bound view is of a depth texture (SET_SRVS keeps it; a view's texture never changes and ids are never reused, so the flag is computed once
// per view). A program that samples nothing as 'depth' needs the scan below only when one of its texture slots is in the mask: most draws skip it (it was ~4 % of this worker).
function srvIsDepth(id) {
	const srv = objs.get(id);
	if (!srv) return false;
	if (srv.depthView === undefined) { const t = !srv.isBuf ? objs.get(srv.res) : null; srv.depthView = !!(t && t.kind === 'texture' && isDepthTex(t)); }
	return srv.depthView;
}
function prepareDepthProxies(prog, stage) {
	const texs = prog.texBindings || (prog.texBindings = prog.info.bindings.filter((b) => b.kind === 'texture'));
	if (!texs.length) return;
	let tm = prog.texSlotMask;
	if (!tm) {
		tm = prog.texSlotMask = new Uint32Array(4);
		for (const b of texs) { const k = b.binding - 32; if (k >= 0 && k < 128) tm[k >> 5] |= 1 << (k & 31); }
		prog.samplesDepth = texs.some((b) => b.sample === 'depth');
	}
	if (!prog.samplesDepth) { const dm = depthSlots[stage]; if (!(dm[0] & tm[0]) && !(dm[1] & tm[1]) && !(dm[2] & tm[2]) && !(dm[3] & tm[3])) return; }
	// Most draws bind no depth texture: once a scan found none, skip it until this stage's bindings or the set of resources change (a proxy that exists must be refreshed every time)
	const dp = prog.dpScan || (prog.dpScan = [{ none: false, e: -1, g: -1 }, { none: false, e: -1, g: -1 }, { none: false, e: -1, g: -1 }]), sc = dp[stage];
	if (sc.none && sc.e === bindEpoch[stage] && sc.g === gEpoch) return;
	let any = false;
	for (let i = 0; i < texs.length; i++) {
		const b = texs[i];
		const id = S.srv[stage][b.binding - 32], srv = id ? objs.get(id) : null;
		const t = srv && !srv.isBuf ? objs.get(srv.res) : null;
		if (t && t.kind === 'texture' && isDepthTex(t) && b.sample !== 'depth') { any = true; flushPendingClears(); depthProxy(t, b.sample === 'uint' ? 'stencil' : 'depth'); }		// a proxy refresh reads the texture: pending clears first
		else if (t && t.kind === 'texture' && !isDepthTex(t) && b.sample === 'depth') { any = true; flushPendingClears(); floatToDepthProxy(t); }
	}
	sc.none = !any; sc.e = bindEpoch[stage]; sc.g = gEpoch;
}

// Bind-group fast path: the result of stageBindGroup for a (program, stage) is reused while nothing it depends on changed. bindEpoch[stage] counts binding ops of that stage, gEpoch
// counts destructions of textures/buffers that some bind group referenced (bgUse marks them `inBG`), constant buffers are compared by version, and the ring frame must be the same (the
// packed constants live in it). Creations do not count: ids are never reused and an object's CREATE op precedes every op that binds it, so nothing a cached result references can
// change by a later creation (counting them made streaming, which creates and destroys objects all the time, invalidate every program's fast path).
const bindEpoch = [0, 0, 0];
let gEpoch = 0, sawProxy = false;
let zeroVb = null;
const ZERO_VB_SIZE = 4096;
function zeroVertexBuffer() { return zeroVb || (zeroVb = device.createBuffer({ size: ZERO_VB_SIZE, usage: GPUBufferUsage.VERTEX })); }

function replayBG(e) {
	for (let i = 0; i < e.used.length; i++) e.used[i].enc = encEpoch;
	for (let i = 0; i < e.dirty.length; i++) markColorDirty(e.dirty[i]);
}
// The ids a program's bind group for `group` is built from, as (slot kind, index) pairs: 0/1 constant buffer id/first constant of a pack member, 2 sampler, 3 SRV, 4 UAV. Equal ids
// give an equal bind group (objects never change under an id; destroyed ones bump gEpoch), so an entry whose stage epoch moved on (any binding op of the stage, by any program,
// invalidated it: a third of all lookups) is revalidated by comparing these few ids instead of rebuilding.
function idSources(prog, group) {
	const src = [], bs = prog.groupBindings[group] || [];
	if (prog.pack && bs.some((b) => b.kind === 'uniform' && b.binding !== 15)) for (const m of prog.pack.members) src.push(0, m.binding, 1, m.binding);
	for (const b of bs) {
		if (b.kind === 'sampler' || b.kind === 'sampler-comparison') src.push(2, b.binding - 16);
		else if (b.kind === 'texture') src.push(3, b.binding - 32);
		else if (b.kind === 'read-only-storage' || b.kind === 'storage') { if (b.binding >= 160) src.push(4, b.binding - (b.binding >= 176 ? 176 : 160)); else src.push(3, b.binding - 32); }
		else if (b.kind === 'storage-texture') src.push(4, b.binding - 160);
	}
	return src;
}
function boundId(stage, k, x) { return k === 0 ? S.cb[stage][x].buf : k === 1 ? S.cb[stage][x].first : k === 2 ? S.smp[stage][x] : k === 3 ? S.srv[stage][x] : S.uav[stage][x]; }
function readIds(stage, src) { const out = new Array(src.length >> 1); for (let i = 0; i < src.length; i += 2) out[i >> 1] = boundId(stage, src[i], src[i + 1]); return out; }
function sameIds(stage, src, ids) { for (let i = 0; i < src.length; i += 2) if (boundId(stage, src[i], src[i + 1]) !== ids[i >> 1]) return false; return true; }
// Besides the last result, each (program, stage) keeps its FAST_ALTS previous ones (prog.fastAlt[stage], newest first): programs alternate between a few resource sets (the same
// shader over several texture sets), and a draw that comes back to one of them is revalidated by comparing its ids, as for the last one, instead of taking the slow path (the
// slow path was ~40 % of the bind group time: 1,200 times a frame). The bind group is the very one the slow path would have found in the cache; the side effects are replayed alike.
const FAST_ALTS = 15;
function stageBG(stage, prog, group) {
	let e = prog.fast && prog.fast[stage];
	const src = (prog.idSrc || (prog.idSrc = []))[group] || (prog.idSrc[group] = idSources(prog, group));
	let fastOk = false;
	if (e && !e.noFast && e.gEpoch === gEpoch) {
		if (e.epoch === bindEpoch[stage] || sameIds(stage, src, e.ids)) { e.epoch = bindEpoch[stage]; fastOk = true; }
		else {
			const alts = prog.fastAlt && prog.fastAlt[stage];
			if (alts) for (let i = 0; i < alts.length; i++) {
				const a = alts[i];
				if (a.gEpoch === gEpoch && sameIds(stage, src, a.ids)) {
					alts[i] = e; prog.fast[stage] = a; e = a;		// swap: the last result becomes an earlier one
					e.epoch = bindEpoch[stage]; fastOk = true; bgPath[6]++;
					break;
				}
			}
		}
	}
	if (fastOk) {
		// A result is tied to a frame only by its dynamic constant offset, which points into the ring slot of the frame that packed it.
		if (e.frame === ubo.frame || !e.result.dyn.length) {
			let ok = true;
			for (let i = 0; i < e.objs.length; i++) { const o = e.objs[i]; if (o && o.version !== e.vers[i]) { ok = false; break; } }
			if (ok) { replayBG(e); bgPath[0]++; return e.result; }
		}
		// constants changed, or a new frame: the bind group is the same while the new constants land in the same ring chunk (the chunk is bound whole, the offset is dynamic, and
		// chunk k of every frame slot is the same buffer)
		if (e.chunkId) {
			const a = packCopy(prog, stage);
			if (a && a.chunk.id === e.chunkId) {
				for (let i = 0; i < e.objs.length; i++) { const o = e.objs[i]; e.vers[i] = o ? o.version : -1; }
				e.result.dyn[0] = a.chunk.base + a.off;		// the same result object and offsets array (doDraw compares offsets by value, not identity)
				e.frame = ubo.frame;
				replayBG(e);
				bgPath[1]++;
				return e.result;
			}
		}
	}
	const epoch = bindEpoch[stage], g = gEpoch;
	sawProxy = false;
	bgPath[e ? (e.gEpoch !== gEpoch ? 3 : e.noFast ? 4 : 2) : 5]++;
	const tSlow = opStats ? performance.now() : 0;
	const result = stageBindGroup(stage, prog, group, prog.bgls[group] || (prog.bgls[group] = bindGroupLayoutFor(prog, group, group)));
	if (!prog.fast) { prog.fast = []; progsWithFast.add(prog); }
	{
		// the result being replaced joins the earlier ones (only a usable one: built in this destruction epoch, no depth proxy); a new destruction epoch drops them all
		const old = prog.fast[stage];
		const alts = (prog.fastAlt || (prog.fastAlt = [[], [], []]))[stage];
		if (old && old.gEpoch !== gEpoch) alts.length = 0;
		else if (old && !old.noFast) {
			if (alts.length >= FAST_ALTS) alts.pop();
			alts.unshift(old);
		}
	}
	if (result && prog.pack && result.dyn.length === 1) {
		const a = packCopy(prog, stage);		// (a hit: the slow path just packed it) for the chunk the bind group was created with
		const objsList = [], vers = [];
		for (const m of prog.pack.members) { const c = S.cb[stage][m.binding], o = c.buf ? objs.get(c.buf) : null; objsList.push(o); vers.push(o ? o.version : -1); }
		prog.fast[stage] = { epoch, gEpoch: g, frame: ubo.frame, objs: objsList, vers, result, noFast: sawProxy, chunkId: a ? a.chunk.id : 0, used: bgUsed.slice(0, bgUsedN), dirty: bgDirty.slice(0, bgDirtyN), ids: readIds(stage, src) };
	} else if (result && prog.pack) {
		const objsList = [], vers = [];
		for (const m of prog.pack.members) { const c = S.cb[stage][m.binding], o = c.buf ? objs.get(c.buf) : null; objsList.push(o); vers.push(o ? o.version : -1); }
		prog.fast[stage] = { epoch, gEpoch: g, frame: ubo.frame, objs: objsList, vers, result, noFast: sawProxy, chunkId: 0, used: bgUsed.slice(0, bgUsedN), dirty: bgDirty.slice(0, bgDirtyN), ids: readIds(stage, src) };
	} else if (result) prog.fast[stage] = { epoch, gEpoch: g, frame: ubo.frame, objs: [], vers: [], result, noFast: sawProxy, chunkId: 0, used: bgUsed.slice(0, bgUsedN), dirty: bgDirty.slice(0, bgDirtyN), ids: readIds(stage, src) };
	else prog.fast[stage] = null;
	if (opStats) bgSlowMs += performance.now() - tSlow;
	return result;
}

// Bindings of the group being built, in flat scratch arrays: binding number, resource (sampler / texture view / GPUBuffer), buffer offset (-1: not a buffer binding) and size
// (-1: to the end). The GPUBindGroupEntry objects are only built when the cache misses; most calls hit and built them for nothing.
const sbB = [], sbR = [], sbO = [], sbS = [];
let sbN = 0;
function ent(binding, res, off, size) { sbB[sbN] = binding; sbR[sbN] = res; sbO[sbN] = off; sbS[sbN] = size; sbN++; }
function buildEntries() {
	const entries = new Array(sbN);
	for (let i = 0; i < sbN; i++) {
		const off = sbO[i];
		entries[i] = { binding: sbB[i], resource: off < 0 ? sbR[i] : sbS[i] >= 0 ? { buffer: sbR[i], offset: off, size: sbS[i] } : off ? { buffer: sbR[i], offset: off } : { buffer: sbR[i] } };
	}
	return entries;
}
function noteSamplerApprox(st, prog, slot) {
	// once per sampler object (the approximated-features report; checked on every bind group build before)
	if (st.approxSeen) return;
	st.approxSeen = true;
	const w = st.words;
	if (w[1] === 4 || w[2] === 4 || w[3] === 4) noteApprox('border sampler bound by', prog.label + ' s' + slot);
	if (wf(w[4]) !== 0) noteApprox('MipLODBias sampler bound by', prog.label + ' s' + slot + ' bias ' + wf(w[4]).toFixed(2));
}
function stageBindGroup(stage, prog, group, bgl) {
	// resources of one stage; returns { bg, dyn } or null
	const dyn = [];
	sbN = 0;
	bgUsedN = 0; bgDirtyN = 0;
	const bindings = prog.groupBindings[group] || [];
	// cache key: the layout, the program (its bindings and its constant table) and the stage, then the resource ids of the bindings in order
	bgKeyN = 0;
	bgKey[bgKeyN++] = bgl.__uid || (bgl.__uid = nextUid++);
	bgKey[bgKeyN++] = prog.uid || (prog.uid = nextUid++);
	bgKey[bgKeyN++] = stage;
	for (let bi = 0; bi < bindings.length; bi++) {
		const b = bindings[bi];
		if (b.kind === 'uniform') {
			if (b.binding === 15) {
				if (!prog.consts) { logOnce('c15' + prog.label, 'shader ' + prog.label + ' declares binding 15 but has no constant table'); return null; }
				ent(15, prog.consts, 0, -1);
				continue;
			}
			const a = packCopy(prog, stage);
			if (!a) return null;
			ent(0, a.chunk.buf, 0, prog.pack.size);
			dyn.push(a.chunk.base + a.off);
			bgKey[bgKeyN++] = a.chunk.id;
		} else if (b.kind === 'sampler' || b.kind === 'sampler-comparison') {
			const sid = S.smp[stage][b.binding - 16], st = sid ? objs.get(sid) : null;
			const cmp = b.kind === 'sampler-comparison';
			if (st && st.words) noteSamplerApprox(st, prog, b.binding - 16);
			ent(b.binding, st && st.sampler && !!(st.words[0] & 0x80) === cmp ? st.sampler : dummySampler(cmp), -1, -1);
			bgKey[bgKeyN++] = st ? sid : 0;
		} else if (b.kind === 'texture') {
			const id = S.srv[stage][b.binding - 32];
			const srv = id ? objs.get(id) : null;
			let v = null;
			if (srv && !srv.isBuf) { v = srvView(srv, b); if (v) bgUse(objs.get(srv.res)); }
			ent(b.binding, v || dummyTexture(b), -1, -1);
			bgKey[bgKeyN++] = v ? id : 0;
		} else if (b.kind === 'read-only-storage' || b.kind === 'storage') {
			const isCounter = b.binding >= 176, isUav = b.binding >= 160;
			const id = isUav ? S.uav[stage][b.binding - (isCounter ? 176 : 160)] : S.srv[stage][b.binding - 32];
			const view = id ? objs.get(id) : null;
			const buf = view && view.isBuf ? objs.get(view.res) : null;
			const gb = isCounter ? (buf ? counterBuffer(buf) : dummyBuffer(b.binding)) : (buf && buf.gpu ? buf.gpu : dummyBuffer(b.binding));
			let resOff = 0, resSize = -1;
			if (buf && buf.gpu && !isCounter) {
				const stride = buf.stride || 4, first = view.a, num = view.b;
				const off = first * stride;
				if (off && off % 256 === 0) { resOff = off; if (num && num !== 0xffffffff) resSize = Math.min(num * stride, buf.bytes - off); }
				else if (off) logOnce('bufoff' + prog.label, prog.label + ': buffer view offset ' + off + ' is not 256-aligned; binding the whole buffer');
			}
			ent(b.binding, gb, resOff, resSize);
			if (buf) bgUse(buf);
			bgKey[bgKeyN++] = buf ? id : 0;
			bgKey[bgKeyN++] = resOff;
		} else if (b.kind === 'storage-texture') {
			const uav = S.uav[stage][b.binding - 160] ? objs.get(S.uav[stage][b.binding - 160]) : null;
			const t = uav && !uav.isBuf ? objs.get(uav.res) : null;
			if (!t) { logOnce('nouavtex' + prog.label, prog.label + ': storage texture u' + (b.binding - 160) + ' has no UAV bound'); return null; }
			const key2 = b.dim + ':' + t.format;
			let v = uav.views.get(key2);
			if (!v) {
				const d = { dimension: b.dim, baseMipLevel: uav.a, mipLevelCount: 1 };
				if (b.dim === '2d-array') { d.baseArrayLayer = uav.vdim === 5 ? uav.b : 0; d.arrayLayerCount = uav.vdim === 5 ? uav.c : t.desc.size.depthOrArrayLayers; }
				else if (b.dim === '2d') d.baseArrayLayer = uav.vdim === 5 ? uav.b : 0;
				try { v = t.tex.createView(d); } catch (e) { logOnce('uavview' + prog.label, 'UAV view failed: ' + e.message); return null; }
				uav.views.set(key2, v);
			}
			ent(b.binding, v, -1, -1);
			bgUse(t); markColorDirty(t); bgDirty[bgDirtyN++] = t;
			bgKey[bgKeyN++] = S.uav[stage][b.binding - 160];
		} else {
			logOnce('bk' + b.kind, 'unsupported binding kind ' + b.kind);
			return null;
		}
	}
	let h = 0x811c9dc5 | 0;
	for (let i = 0; i < bgKeyN; i++) h = Math.imul(h ^ bgKey[i], 16777619);
	h &= 0x3fffffff;
	const head = bindGroupCache.get(h);
	let e = head;
	for (; e; e = e.next) {
		const k = e.k;
		if (k.length !== bgKeyN) continue;
		let i = 0;
		while (i < bgKeyN && k[i] === bgKey[i]) i++;
		if (i === bgKeyN) break;
	}
	if (!e) {
		e = { k: bgKey.slice(0, bgKeyN), bg: device.createBindGroup({ layout: bgl, entries: buildEntries() }), next: head || null };
		bgCreated++;
		bindGroupCache.set(h, e);
		trimBindGroups();
	}
	return { bg: e.bg, dyn };
}
// Side effects of building a bind group that must also happen when stageBG reuses it: the bound resources are in use by this encoder (an upload to them must flush first)
// and UAV textures were written (their depth proxies go stale). stageBindGroup collects them here, stageBG keeps a copy with the cached result and replays it.
const bgUsed = [], bgDirty = [];
let bgUsedN = 0, bgDirtyN = 0;		// used length of the two scratch lists (resetting a counter is cheaper than .length = 0)
function bgUse(o) { if (o) { usedInEncoder.add(o); bgUsed[bgUsedN++] = o; o.inBG = true; } }
// Bind groups by a 30-bit hash of their numeric key (stageBindGroup), each bucket a chain of { k: key, bg, next }. The string keys this replaced (built by concatenation and
// hashed on every lookup) were ~40 % of stageBindGroup, which runs for every draw whose program's previous bindings changed.
const bindGroupCache = new Map();
const bgKey = [];
let bgKeyN = 0, nextUid = 1;
let bgCreated = 0, bgCreated0 = 0, bgEvicted = 0;
// Every cached bind group holds Direct3D descriptors (and references to the views/textures in it) until the JS object is collected. Keys contain resource ids, which are never reused,
// so an entry whose texture was destroyed (streaming does this constantly) is dead weight that would otherwise live forever: in a long session that exhausted the descriptor heaps
// (`CreateDescriptorHeap failed with E_OUTOFMEMORY`, device lost, black screen). Keep the newest BG_LIMIT; older ones are rebuilt on demand (cheap).
const BG_LIMIT = 24000;
function trimBindGroups() {
	if (bindGroupCache.size <= BG_LIMIT * 1.5) return;
	let drop = bindGroupCache.size - BG_LIMIT;
	for (const k of bindGroupCache.keys()) { bindGroupCache.delete(k); bgEvicted++; if (--drop <= 0) break; }
	for (const prog of progsWithFast) { prog.fast = null; prog.fastAlt = null; }		// the fast path holds bind groups too
}
const progsWithFast = new Set();

// Draw isolation (page ?dbg=1): the page writes a draw limit N into the input block; only the first N draws of every frame run, and the pipeline of the
// last one that ran is reported back, so a user can find which draw paints an artifact. -1 = off.
let dbgIdx = 0, dbgFrameDraw = 0, dbgLastLabel = '', dbgChannel = null, dbgLastPost = 0;
const skipReasons = new Map();
// D3D11 features the mirror approximates or ignores: what is used (by pipeline label / sampler), counted for the exit report
const approx = new Map();
function noteApprox(feature, detail) { const k = feature + ': ' + detail; approx.set(k, (approx.get(k) || 0) + 1); }
function skipDraw(why) { skippedDraws++; skipReasons.set(why, (skipReasons.get(why) || 0) + 1); }

// Dynamic offsets through the typed-array overload (spec: dynamicOffsetsData, start, length): Chrome converts a JS array argument to a new sequence on every call. Browser only:
// the Node binding is not known to implement that overload.
const dynOffsets = new Uint32Array(8);
function setBG(enc, index, g) {
	const n = g.dyn.length;
	apiN[1]++;
	if (!n) enc.setBindGroup(index, g.bg);
	else if (isNode) enc.setBindGroup(index, g.bg, g.dyn);
	else { for (let i = 0; i < n; i++) dynOffsets[i] = g.dyn[i]; enc.setBindGroup(index, g.bg, dynOffsets, 0, n); }
}
function isBound(id) {
	if (S.layout === id || S.blend.id === id || S.dss.id === id || S.rs === id || S.ib.buf === id || S.shader[0] === id || S.shader[1] === id || S.shader[2] === id) return true;
	for (let i = 0; i < S.vb.length; i++) if (S.vb[i].buf === id) return true;
	return false;
}
function setScissorOnce(x, y, w, h) {
	const o = passSt.sc;
	if (o && o[0] === x && o[1] === y && o[2] === w && o[3] === h) return;
	pass.setScissorRect(x, y, w, h); apiN[5]++;
	const sc = passSt.sc || (passSt.sc = [0, 0, 0, 0]); sc[0] = x; sc[1] = y; sc[2] = w; sc[3] = h;
}

function doDraw(p) {
	// kind (0 draw, 1 indexed, 2 instanced, 3 indexed instanced), a..: vertexCount/indexCount, instanceCount, start, baseVertex, startInstance
	let dbgLimit = -1;
	if (dbgIdx) {
		dbgLimit = Atomics.load(i32, dbgIdx);
		if (dbgLimit >= 0 && dbgFrameDraw >= dbgLimit) { dbgFrameDraw++; return; }
		dbgFrameDraw++;
	}
	const kind = u32[p], count = u32[p + 1], inst = u32[p + 2], start = u32[p + 3], baseVertex = u32[p + 4] | 0, startInstance = u32[p + 5];
	const vsObj = S.shader[0] ? objs.get(S.shader[0]) : null;
	if (!vsObj) { skipDraw('if (!vsObj) { skippedDraws++; return; }'); return; }
	const psObj = S.shader[1] ? objs.get(S.shader[1]) : null;
	const layout = S.layout ? objs.get(S.layout) : null;
	if (!layout) { skipDraw('if (!layout) { skippedDraws++; return; }'); return; }
	let tq = opStats ? performance.now() : 0;
	const vsProg = shaderProgram(vsObj);
	const psProg = psObj ? shaderProgram(psObj) : null;
	if (!vsProg || (psObj && !psProg)) { skipDraw('if (!vsProg || (psObj && !psProg)) { skippedDraws++; return;'); return; }
	prepareDepthProxies(vsProg, 0);
	if (psProg) prepareDepthProxies(psProg, 1);
	if (!ensurePass()) { skipDraw('if (!ensurePass()) { skippedDraws++; return; }'); return; }
	let pl;
	if (!pdirty && lastPl && lastPlPass === passInfo) pl = lastPl;
	else {
		pl = getPipeline(vsObj, psObj, vsProg, psProg, layout, passInfo.rtInfo, passInfo.dsFormat);
		if (pl === PIPELINE_PENDING) {
			pl = oneShotPipeline(vsObj, psObj, vsProg, psProg, layout);		// a one-shot target is never drawn with holes
			if (!pl) { pendingSkips++; skippedDraws++; return; }		// still compiling: looked up again by the next draw (pdirty stays set)
		}
		lastPl = pl; lastPlPass = passInfo; pdirty = false;
	}
	if (!pl) { skipDraw('if (!pl) { skippedDraws++; return; }'); return; }
	if (passSt.pl !== pl) { pass.setPipeline(pl); passSt.pl = pl; apiN[0]++; }
	if (opStats) { const tn = performance.now(); drawT[0] += tn - tq; tq = tn; }
	if (dbgIdx && dbgLimit >= 0 && dbgFrameDraw === dbgLimit) {
		const t0 = passInfo.rtInfo && passInfo.rtInfo[0];
		dbgLastLabel = '#' + (dbgFrameDraw - 1) + ' ' + (pl.label || '?') + ' target ' + (t0 ? t0.format : 'depth only') + ' ' + passInfo.width + 'x' + passInfo.height + ' n=' + count + (inst > 1 ? ' x' + inst : '');
	}
	// bind groups
	const g0 = vsProg.groupBindings[0] ? stageBG(0, vsProg, 0) : null;
	const g1 = psProg && psProg.groupBindings[1] ? stageBG(1, psProg, 1) : null;
	if (vsProg.groupBindings[0] && !g0) { skipDraw('if (vsProg.groupBindings[0] && !g0) { skippedDraws++; return'); return; }
	if (psProg && psProg.groupBindings[1] && !g1) { skipDraw('if (psProg && psProg.groupBindings[1] && !g1) { skippedDraws'); return; }
	if (g0) { const d = g0.dyn.length ? g0.dyn[0] : -1; if (passSt.bg0 !== g0.bg || passSt.dyn0 !== d) { if (opStats) bgWhy[passSt.bg0 === g0.bg ? 0 : 1]++; setBG(pass, 0, g0); passSt.bg0 = g0.bg; passSt.dyn0 = d; } }
	if (g1) { const d = g1.dyn.length ? g1.dyn[0] : -1; if (passSt.bg1 !== g1.bg || passSt.dyn1 !== d) { if (opStats) bgWhy[passSt.bg1 === g1.bg ? 2 : 3]++; setBG(pass, 1, g1); passSt.bg1 = g1.bg; passSt.dyn1 = d; } }
	if (opStats) { const tn = performance.now(); drawT[1] += tn - tq; tq = tn; }
	// vertex / index buffers (baseVertex and startInstance are folded into the buffer offsets: SV_VertexID is zero based)
	const indexed = kind === 4 || (kind < 4 && (kind & 1) !== 0);
	// D3D's SV_VertexID / SV_InstanceID do not include the draw's base vertex / start instance (and this port treats StartVertexLocation the same); WebGPU's vertex_index / instance_index
	// do. Only for vertex shaders that read them are the starts folded into the vertex buffer offsets, which re-binds the buffers whenever a start changes; every other draw passes the
	// starts to the draw call and keeps its vertex buffers bound across draws.
	const foldV = vsProg.vid, foldI = vsProg.iid;
	const lslots = layout.slots;
	// base vertex from the buffers' arena offsets (buffer arenas): the vertex slots are bound where their mesh's vertex 0 would be if it started bv vertices in, so the
	// bindings stay the same from mesh to mesh in an arena; not for indirect draws (their arguments are absolute) or programs that fold the base into the offsets
	let bv = 0;
	if (!foldV && kind < 4) {
		let m = Infinity;
		for (let k = 0; k < lslots.length; k++) {
			const e = lslots[k];
			if (e.cls === 1) continue;
			const vb = S.vb[e.slot], st = vb.stride;
			if (!st) continue;
			if (st & 3) { m = Infinity; break; }		// offsets would not stay 4-byte aligned: bind absolute
			const o = vb.buf ? objs.get(vb.buf) : null;
			if (!o || !o.gpu) continue;
			const q = Math.floor((o.base + vb.offset) / st);
			if (q < m) m = q;
		}
		if (m !== Infinity) bv = m;
	}
	const vFirst = indexed || foldV ? 0 : start + bv, iFirst = foldI ? 0 : startInstance;
	for (let k = 0; k < lslots.length; k++) {
		const e = lslots[k];
		const vb = S.vb[e.slot], o = vb.buf ? objs.get(vb.buf) : null;
		if (!o || !o.gpu) {		// unbound vertex slot: D3D reads zeros
			const z = zeroVertexBuffer();
			if (passSt.vb[e.slot] !== z || passSt.vbo[e.slot] !== 0) { pass.setVertexBuffer(e.slot, z); passSt.vb[e.slot] = z; passSt.vbo[e.slot] = 0; apiN[2]++; }
			vbAvail[e.slot] = ZERO_VB_SIZE;
			continue;
		}
		const shift = e.cls === 1 ? (foldI ? startInstance * vb.stride : 0) : (foldV ? (indexed ? baseVertex : start) * vb.stride : 0);
		const rel = vb.offset + shift < 0 ? 0 : vb.offset + shift;
		const voff = o.base + rel - (e.cls === 1 ? 0 : bv * vb.stride);
		if (passSt.vb[e.slot] !== o.gpu || passSt.vbo[e.slot] !== voff) { pass.setVertexBuffer(e.slot, o.gpu, voff); passSt.vb[e.slot] = o.gpu; passSt.vbo[e.slot] = voff; apiN[2]++; }
		vbAvail[e.slot] = o.base + o.bytes - voff;
		usedInEncoder.add(o);
		if (o.arenaCand && !o.relocQ && vb.stride) queueReloc(o, vb.stride);
	}
	let ibMax = Infinity, ibFirst = 0;
	if (indexed) {
		const ib = objs.get(S.ib.buf);
		if (!ib || !ib.gpu) { skipDraw('if (!ib || !ib.gpu) { skippedDraws++; return; }'); return; }
		const ifmt = S.ib.fmt === 57 ? 'uint16' : 'uint32', isz = ifmt === 'uint16' ? 2 : 4;
		ibMax = Math.floor((ib.bytes - S.ib.offset) / isz) - start;
		// in an arena the index buffer stays bound at offset 0 and the draw's firstIndex points at the mesh (not for indirect draws: their arguments are absolute)
		const ibAbs = ib.base + S.ib.offset;
		let ibOff = ibAbs;
		ibFirst = 0;
		if (kind < 4 && ibAbs % isz === 0) { ibOff = 0; ibFirst = ibAbs / isz; }
		if (passSt.ib !== ib.gpu || passSt.ibFmt !== ifmt || passSt.ibOff !== ibOff) { pass.setIndexBuffer(ib.gpu, ifmt, ibOff); passSt.ib = ib.gpu; passSt.ibFmt = ifmt; passSt.ibOff = ibOff; apiN[3]++; }
		usedInEncoder.add(ib);
	}
	if (opStats) { const tn = performance.now(); drawT[2] += tn - tq; tq = tn; }
	// dynamic state
	if (S.viewports.length) {
		const v = S.viewports[0], o = passSt.vp;
		if (!o || o[0] !== v[0] || o[1] !== v[1] || o[2] !== v[2] || o[3] !== v[3] || o[4] !== v[4] || o[5] !== v[5]) {
			pass.setViewport(v[0], v[1], Math.max(1, v[2]), Math.max(1, v[3]), v[4], v[5]); apiN[4]++;
			const vp = passSt.vp || (passSt.vp = [0, 0, 0, 0, 0, 0]); for (let i = 0; i < 6; i++) vp[i] = v[i];
		}
	}
	const rs = S.rs ? objs.get(S.rs) : null;
	if (rs && rs.words[7] && S.scissors.length) {
		const c = S.scissors[0], x0 = Math.min(passInfo.width, c[0]), y0 = Math.min(passInfo.height, c[1]), x1 = Math.min(passInfo.width, Math.max(x0, c[2])), y1 = Math.min(passInfo.height, Math.max(y0, c[3]));
		setScissorOnce(x0, y0, x1 - x0, y1 - y0);
	} else setScissorOnce(0, 0, passInfo.width, passInfo.height);
	const bf = S.blend.factor, ob = passSt.bf;
	if (!ob || ob[0] !== bf[0] || ob[1] !== bf[1] || ob[2] !== bf[2] || ob[3] !== bf[3]) { pass.setBlendConstant(bf); apiN[6]++; const sb = passSt.bf || (passSt.bf = [0, 0, 0, 0]); sb[0] = bf[0]; sb[1] = bf[1]; sb[2] = bf[2]; sb[3] = bf[3]; }
	if (passSt.sref !== S.dss.ref) { pass.setStencilReference(S.dss.ref); passSt.sref = S.dss.ref; apiN[7]++; }
	if (debugPs && psProg && psProg.label.includes(debugPs) && debugPsSeen < debugPsN) { debugPsSeen++; dumpDraw(kind, count, inst, start, baseVertex, vsProg, psProg, layout, g0, g1, true); debugPsProbe = { ps: psProg }; }
	if (debugDraw && drawCount >= debugDraw && drawCount < debugDraw + debugDrawN) dumpDraw(kind, count, inst, start, baseVertex, vsProg, psProg, layout, g0, g1);
	if (opStats) { const tn = performance.now(); drawT[3] += tn - tq; tq = tn; }
	if (kind >= 4) {
		const args = objs.get(u32[p + 1]);
		if (!args || !args.gpu) { skipDraw('indirect draw without an argument buffer'); return; }
		usedInEncoder.add(args);
		if (kind === 4) pass.drawIndexedIndirect(args.gpu, u32[p + 2]); else pass.drawIndirect(args.gpu, u32[p + 2]);
		indirectDraws++;
	} else {
		// D3D11 reads zeros past the end of a vertex/index buffer; WebGPU rejects the draw, and an invalid draw invalidates the whole command buffer: every draw of that submit
		// is lost (seen in play: a frame's 3D vanished while the UI, submitted later, kept drawing over the stale image). Clamp the counts to what the bound buffers hold; the
		// elements dropped are the ones D3D would have fed zeros.
		let dCount = count, dInst = inst;
		const req = pl.vbReq || [];
		for (let i = 0; i < req.length; i++) {
			const r = req[i], avail = vbAvail[r.slot];
			const n = avail < r.last ? 0 : (r.stride ? Math.floor((avail - r.last) / r.stride) + 1 : Infinity);
			if (r.instance) { if (dInst > n - iFirst) dInst = n - iFirst; } else if (!indexed && dCount > n - vFirst) dCount = n - vFirst;
		}
		if (indexed && dCount > ibMax) dCount = Math.max(0, ibMax);
		if (dCount !== count || dInst !== inst) {
			clampedDraws++;
			logOnce('clamp' + pl.label, 'draw clamped to its buffers (' + pl.label + '): ' + (indexed ? 'indexed ' : '') + count + ' x ' + inst + ' -> ' + dCount + ' x ' + dInst);
			if (dCount <= 0 || dInst <= 0) { skipDraw('vertex/instance/index buffer smaller than the draw'); return; }
		}
		if (indexed) pass.drawIndexed(dCount, dInst, start + ibFirst, (foldV ? 0 : baseVertex) + bv, iFirst);
		else pass.draw(dCount, dInst, vFirst, iFirst);
	}
	if (opStats) drawT[4] += performance.now() - tq;
	drawCount++;
	hangCur.draws++;
	if (kind >= 4) hangCur.indirect++;
	else {
		const hv = (count || 0) * Math.max(1, inst || 1);
		hangCur.verts += hv;
		if (hv > hangCur.maxV) { hangCur.maxV = hv; hangCur.maxLabel = vsProg.label + ' + ' + (psProg ? psProg.label : '-') + ' -> ' + passInfo.width + 'x' + passInfo.height; }
	}
	if (nanHuntState === 2) { nanHuntLabel = vsProg.label + ' + ' + (psProg ? psProg.label : '-') + ' (draw ' + drawCount + ')'; nanHuntPs = psProg; }
	if (shotEvery || shotAllRt) {
		const t0 = S.rt[0].tex ? objs.get(S.rt[0].tex) : null;
		const tk = 'rt0=' + S.rt[0].tex + (t0 ? '(' + t0.desc.size.width + 'x' + t0.desc.size.height + ' ' + t0.format + ')' : '') + ' ds=' + S.ds.tex;
		frameStats.targets.set(tk, (frameStats.targets.get(tk) || 0) + 1);
		for (const r of S.rt) if (r.tex) frameStats.rts.add(r.tex);
		frameStats.pipes.set(vsProg.label + ' + ' + (psProg ? psProg.label : '-'), (frameStats.pipes.get(vsProg.label + ' + ' + (psProg ? psProg.label : '-')) || 0) + 1);
	}
}
const debugPs = isNode ? (process.env.WGPU_DEBUG_PS || '') : (new URLSearchParams(self.location.search).get('dbgps') || ''), debugPsN = isNode ? +(process.env.WGPU_DEBUG_PS_N || 2) : +(new URLSearchParams(self.location.search).get('dbgpsn') || 2);
let debugPsSeen = 0, debugPsProbe = null;
const debugDraw = isNode ? +(process.env.WGPU_DEBUG_DRAW || 0) : 0, debugDrawN = isNode ? +(process.env.WGPU_DEBUG_DRAW_N || 1) : 0;
function dumpDraw(kind, count, inst, start, baseVertex, vsProg, psProg, layout, g0, g1, allSrv) {
	const rs = S.rs ? objs.get(S.rs) : null, bl = S.blend.id ? objs.get(S.blend.id) : null, ds = S.dss.id ? objs.get(S.dss.id) : null;
	const lines = ['DRAW #' + drawCount + ' kind ' + kind + ' count ' + count + ' inst ' + inst + ' start ' + start + ' base ' + baseVertex + ' ' + vsProg.label + ' + ' + (psProg ? psProg.label : '-'),
		'  viewport ' + JSON.stringify(S.viewports[0]) + ' scissor ' + JSON.stringify(S.scissors[0]) + ' topo ' + S.topo + ' rt0 ' + S.rt[0].tex + ' ds ' + S.ds.tex,
		'  raster ' + (rs ? rs.words.join(',') : 'default') + ' | blend ' + (bl ? bl.words.slice(0, 10).join(',') : 'default') + ' | dss ' + (ds ? ds.words.join(',') : 'default'),
		'  vs pack ' + (vsProg.pack ? vsProg.pack.members.map((m) => 'b' + m.binding + ':' + m.size).join(' ') : 'none') + ' | ps pack ' + (psProg && psProg.pack ? psProg.pack.members.map((m) => 'b' + m.binding + ':' + m.size).join(' ') : 'none')];
	for (const e of layout.els) {
		const vb = S.vb[e.slot], o = vb.buf ? objs.get(vb.buf) : null;
		if (o && o.dbg) lines.push('  vb bytes @' + vb.offset + ': ' + Array.from(o.dbg.subarray(vb.offset, vb.offset + 40)).join(','));
		lines.push('  el slot ' + e.slot + ' fmt ' + e.fmt + ' off ' + e.offset + ' vb ' + vb.buf + ' stride ' + vb.stride + ' voff ' + vb.offset + (o ? ' size ' + o.size : ' UNBOUND'));
	}
	for (const [st, prog] of [[0, vsProg], [1, psProg]]) {
		if (!prog || !prog.pack) continue;
		for (const m of prog.pack.members) {
			const c = S.cb[st][m.binding], o = c.buf ? objs.get(c.buf) : null;
			lines.push('  ' + STAGE_NAME[st] + ' cb b' + m.binding + ' buf ' + c.buf + (o && o.shadow ? ' v' + o.version + ' [' + Array.from(new Float32Array(o.shadow.buffer, o.shadow.byteOffset, Math.min(48, o.shadow.length >> 2))).map((x) => +x.toPrecision(4)).join(',') + ']' : ' NO SHADOW'));
		}
	}
	for (let i = 0; i < (allSrv ? 32 : 8); i++) {
		const sid = S.srv[1][i], srv = sid ? objs.get(sid) : null, t = srv ? objs.get(srv.res) : null;
		if (t) lines.push('  ps srv t' + i + ' -> res ' + srv.res + ' ' + t.format + ' ' + t.desc.size.width + 'x' + t.desc.size.height + ' mips ' + t.desc.mipLevelCount + ' uploads ' + (t.uploads || 0) + ' ' + (t.lastUpload || ''));
	}
	lines.push('  srv ps ' + S.srv[1].slice(0, 8).join(',') + ' smp ' + S.smp[1].slice(0, 4).join(','));
	logLine(lines.join('\n'));
}
async function probeUavs() {
	flush();
	for (let i = 0; i < 8; i++) {
		const uid = S.uav[2][i], u = uid ? objs.get(uid) : null, t = u && !u.isBuf ? objs.get(u.res) : null;
		if (!t || t.tex.width * t.tex.height > 4096 || !TEXTURE_PROBE[t.format]) continue;
		const bpp = TEXTURE_PROBE[t.format], w = t.tex.width, h = t.tex.height, bpr = Math.ceil(w * bpp / 256) * 256;
		const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = device.createCommandEncoder();
		enc.copyTextureToBuffer({ texture: t.tex }, { buffer: rb, bytesPerRow: bpr }, { width: w, height: h });
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const raw = new DataView(rb.getMappedRange().slice(0));
		const vals = [];
		for (let k = 0; k < Math.min(8, bpp / 4 * w * h); k++) vals.push(raw.getFloat32(k * 4, true));
		logLine('  after dispatch: uav u' + i + ' ' + t.format + ' ' + w + 'x' + h + ' first values ' + vals.map((v) => +v.toPrecision(5)).join(','));
		rb.unmap(); rb.destroy();
	}
}

async function probeSmallSrvs() {
	// print the contents of tiny bound textures (exposure/luminance values) for the draw dumped by WGPU_DEBUG_PS
	if (!debugPsProbe) return;
	debugPsProbe = null;
	flush();
	const cand = [];
	for (let i = 0; i < 32; i++) { const sid = S.srv[1][i], srv = sid ? objs.get(sid) : null; if (srv && !srv.isBuf) cand.push(['t' + i, objs.get(srv.res)]); }
	for (let i = 0; i < 8; i++) if (S.rt[i].tex) cand.push(['RT' + i, objs.get(S.rt[i].tex)]);
	for (const [name, t] of cand) {
		if (!t || t.tex.width * t.tex.height > 1024 || !TEXTURE_PROBE[t.format]) continue;
		const bpp = TEXTURE_PROBE[t.format], w = t.tex.width, h = t.tex.height, bpr = Math.ceil(w * bpp / 256) * 256;
		const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = device.createCommandEncoder();
		enc.copyTextureToBuffer({ texture: t.tex }, { buffer: rb, bytesPerRow: bpr }, { width: w, height: h });
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const raw = new DataView(rb.getMappedRange().slice(0));
		const vals = [];
		for (let k = 0; k < Math.min(8, bpp / 4 * w * h); k++) vals.push(t.format.includes('16float') ? halfToFloat(raw.getUint16(k * 2, true)) : raw.getFloat32(k * 4, true));
		logLine('  small texture ' + name + ' ' + t.format + ' ' + w + 'x' + h + ' first values ' + vals.map((v) => +v.toPrecision(5)).join(','));
		rb.unmap(); rb.destroy();
	}
}
const TEXTURE_PROBE = { 'r32float': 4, 'rg32float': 8, 'rgba32float': 16, 'r16float': 2, 'rg16float': 4, 'rgba16float': 8 };

async function probeTarget() {
	const r = S.rt[0], t = r.tex ? objs.get(r.tex) : null;
	if (!t) return;
	flush();
	const w = t.desc.size.width, h = t.desc.size.height, bpr = Math.ceil(w * 4 / 256) * 256;
	const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyTextureToBuffer({ texture: t.tex }, { buffer: rb, bytesPerRow: bpr }, { width: w, height: h });
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	const src = new Uint8Array(rb.getMappedRange());
	let sum = 0, nz = 0;
	for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * bpr + x * 4; const v = src[i] + src[i + 1] + src[i + 2]; sum += v; if (v) nz++; }
	rb.unmap(); rb.destroy();
	logLine('  probe after draw #' + (drawCount - 1) + ': non-black pixels ' + nz + ' of ' + w * h);
}
const frameStats = { targets: new Map(), pipes: new Map(), rts: new Set() };
function dumpFrameStats() {
	if (approx.size) logLine('approximated D3D features: ' + [...approx].sort((a, b) => b[1] - a[1]).filter(([k]) => !k.startsWith('MipLODBias')).slice(0, 60).map(([k, n]) => k + ' x' + n).join(' | '));
	if (skipReasons.size) logLine('skipped draws by reason: ' + [...skipReasons].map(([k, n]) => k + ' x' + n).join(' | '));
	// one line per entry: the joined form was cut off by the server's line limit
	for (const [k, n] of [...frameStats.targets].sort((a, b) => b[1] - a[1]).slice(0, 16)) logLine('draws by target: ' + k + ' x' + n);
	for (const [k, n] of [...frameStats.pipes].sort((a, b) => b[1] - a[1]).slice(0, 24)) logLine('draws by pipeline: ' + k + ' x' + n);
	frameStats.targets.clear(); frameStats.pipes.clear();
}
async function dumpAllTargets() {
	const ids = [...frameStats.rts];
	frameStats.rts.clear();
	for (const tid of ids.slice(0, 24)) { const t = objs.get(tid); if (t && t.desc.size.width >= 64) await screenshot(tid, shotPrefix + 'rt' + tid + '_' + String(presentCount).padStart(6, '0') + '.png'); }
}

// ---- copies (GPU to GPU) ------------------------------------------------------------------------------------------------------------
function subresourceOf(t, sub) {
	const mips = t.desc.mipLevelCount;
	return { mip: sub % mips, layer: Math.floor(sub / mips) };
}
function mipSize(t, mip) {
	const d = t.desc;
	return { w: Math.max(1, d.size.width >> mip), h: Math.max(1, d.size.height >> mip), d: d.dimension === '3d' ? Math.max(1, d.size.depthOrArrayLayers >> mip) : 1 };
}
// D3D11 allows CopySubresourceRegion between a block-compressed texture and an uncompressed one whose texel size equals the block size (one texel = one
// block: the GPU block compressor of the head blend renders to a small R16G16B16A16/R32G32 target and copies it into a BC1/BC3 texture). WebGPU refuses
// texture-to-texture copies between the formats; the bytes go through a buffer, which is format agnostic.
function blockBytes(format) { return /^(bc1|bc4)/.test(format) ? 8 : /^bc/.test(format) ? 16 : 0; }
function texelBytesOf(format) {
	if (/^(rgba32|rgba16|rg32|r32g32)/.test(format)) return format.startsWith('rgba32') ? 16 : 8;
	if (/^(rgba8|bgra8|r32|rg16|rgb10|rg11|rgb9)/.test(format)) return 4;
	if (/^(rg8|r16)/.test(format)) return 2;
	return /^r8/.test(format) ? 1 : 0;
}
let scratchBuf = null;
function scratch(size) {
	if (!scratchBuf || scratchBuf.size < size) scratchBuf = device.createBuffer({ size: Math.max(size, 1 << 16), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
	return scratchBuf;
}
function copyThroughBuffer(s, ss, d, ds, w, h, hasBox, l, t, dx, dy) {
	const sb = blockBytes(s.format), db = blockBytes(d.format);
	const bytes = sb || db;		// bytes per block == bytes per texel of the other side
	// number of blocks/texels copied (in units of the *uncompressed* side)
	const cw = sb ? Math.ceil(w / 4) : w, ch = sb ? Math.ceil(h / 4) : h;
	const bpr = Math.ceil(cw * bytes / 256) * 256;
	const buf = scratch(bpr * ch);
	const so = { x: hasBox ? l : 0, y: hasBox ? t : 0, z: ss.layer }, dO = { x: dx, y: dy, z: ds.layer };
	const enc = getEncoder();
	enc.copyTextureToBuffer({ texture: s.tex, mipLevel: ss.mip, origin: so }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: ch }, { width: sb ? cw * 4 : cw, height: sb ? ch * 4 : ch, depthOrArrayLayers: 1 });
	enc.copyBufferToTexture({ buffer: buf, bytesPerRow: bpr, rowsPerImage: ch }, { texture: d.tex, mipLevel: ds.mip, origin: dO }, { width: db ? cw * 4 : cw, height: db ? ch * 4 : ch, depthOrArrayLayers: 1 });
}
function copyRegion(dstId, dstSub, dx, dy, dz, srcId, srcSub, hasBox, l, t, f, r, b, bk) {
	const s = objs.get(srcId), d = objs.get(dstId);
	if (!s || !d) return;
	endPass();
	if (s.kind === 'buffer') {
		if (!s.gpu || !d.gpu) return;
		const size = hasBox ? r - l : Math.min(s.size, d.size);
		getEncoder().copyBufferToBuffer(s.gpu, s.base + (hasBox ? l : 0), d.gpu, d.base + dx, size & ~3);
		usedInEncoder.add(s); usedInEncoder.add(d);
		return;
	}
	if (s.kind !== 'texture' || d.kind !== 'texture') return;
	const ss = subresourceOf(s, srcSub), ds = subresourceOf(d, dstSub);
	const m = mipSize(s, ss.mip);
	const w = hasBox ? r - l : m.w, h = hasBox ? b - t : m.h, dep = hasBox ? bk - f : m.d;
	const three = s.desc.dimension === '3d';
	if (s.format !== d.format && !three && d.desc.dimension !== '3d' && (blockBytes(s.format) !== 0) !== (blockBytes(d.format) !== 0)
		&& (blockBytes(s.format) || blockBytes(d.format)) === (texelBytesOf(s.format) || texelBytesOf(d.format))) {
		copyThroughBuffer(s, ss, d, ds, w, h, hasBox, l, t, dx, dy);
		markDepthDirty(d); markColorDirty(d);
		usedInEncoder.add(s); usedInEncoder.add(d);
		return;
	}
	try {
		getEncoder().copyTextureToTexture(
			{ texture: s.tex, mipLevel: ss.mip, origin: { x: hasBox ? l : 0, y: hasBox ? t : 0, z: three ? (hasBox ? f : 0) : ss.layer } },
			{ texture: d.tex, mipLevel: ds.mip, origin: { x: dx, y: dy, z: d.desc.dimension === '3d' ? dz : ds.layer } },
			{ width: w, height: h, depthOrArrayLayers: three ? dep : 1 });
	} catch (e) { logOnce('copyfail', 'copyTextureToTexture failed: ' + e.message); }
	markDepthDirty(d); markColorDirty(d);
	usedInEncoder.add(s); usedInEncoder.add(d);
}
function copyResource(dstId, srcId) {
	const s = objs.get(srcId), d = objs.get(dstId);
	if (!s || !d) return;
	if (s.kind === 'buffer') { copyRegion(dstId, 0, 0, 0, 0, srcId, 0, 0, 0, 0, 0, 0, 0, 0); return; }
	if (s.kind !== 'texture' || d.kind !== 'texture') return;
	endPass();
	const mips = Math.min(s.desc.mipLevelCount, d.desc.mipLevelCount);
	for (let mip = 0; mip < mips; mip++) {
		const m = mipSize(s, mip);
		const layers = s.desc.dimension === '3d' ? m.d : s.desc.size.depthOrArrayLayers;
		try {
			getEncoder().copyTextureToTexture({ texture: s.tex, mipLevel: mip }, { texture: d.tex, mipLevel: mip }, { width: m.w, height: m.h, depthOrArrayLayers: layers });
		} catch (e) { logOnce('copyfail2', 'copyTextureToTexture (resource) failed: ' + e.message); }
	}
	markDepthDirty(d); markColorDirty(d);
	usedInEncoder.add(s); usedInEncoder.add(d);
}
function resolve(dstId, dstSub, srcId, srcSub) {
	const s = objs.get(srcId), d = objs.get(dstId);
	if (!s || !d || s.kind !== 'texture' || d.kind !== 'texture') return;
	endPass();
	const ss = subresourceOf(s, srcSub), ds = subresourceOf(d, dstSub);
	const sv = s.tex.createView({ baseMipLevel: ss.mip, mipLevelCount: 1, baseArrayLayer: ss.layer, arrayLayerCount: 1, dimension: '2d' });
	const dv = d.tex.createView({ baseMipLevel: ds.mip, mipLevelCount: 1, baseArrayLayer: ds.layer, arrayLayerCount: 1, dimension: '2d' });
	getEncoder().beginRenderPass({ colorAttachments: [{ view: sv, resolveTarget: dv, loadOp: 'load', storeOp: 'discard' }] }).end();
	markColorDirty(d);
	usedInEncoder.add(s); usedInEncoder.add(d);
}

// ---- queries -------------------------------------------------------------------------------------------------------------------------
// Occlusion: the samples passed in the passes between Begin and End (WebGPU reports whether any sample passed, not a count, so the result is
// 0 or 1: fine for the engine's visibility tests, flare intensity is on/off). One query-set slot per (query, pass). Event/timestamp: complete
// when the GPU has finished everything submitted so far. A query's result is stored into a slot in the wasm memory (`done` written last).
// Dawn's D3D12 backend reports occlusion as binary (0 or 1) but the engine compares the count with pixel thresholds (`> 100`), so a query that
// passed reports this many samples: visibility tests work, partial-visibility fades (flares) saturate.
const OCCLUSION_VISIBLE_COUNT = 65536n;
const queries = new Map();
const occlusion = { set: null, capacity: 2048, next: 0, active: null, passSlot: -1, inflight: [] };
const pendingResolve = [], pendingEvents = [];
function queryStore(q, result, seq) {
	refreshViews();
	const base = w32(q.addr);
	// result: low/high words (offset 8), then done (offset 0)
	const lo = Number(BigInt.asUintN(32, BigInt(result))), hi = Number(BigInt.asUintN(32, BigInt(result) >> 32n));
	Atomics.store(i32, base + 2, lo | 0); Atomics.store(i32, base + 3, hi | 0);
	Atomics.store(i32, base, seq | 0);
	Atomics.notify(i32, base);
}
function createQuery(id, type, addr) {
	queries.set(id, { kind: 'query', type, addr, slots: [], seq: 0 });
	objs.set(id, queries.get(id));
	if (!occlusion.set) occlusion.set = device.createQuerySet({ type: 'occlusion', count: occlusion.capacity });
}
// D3D11_QUERY: EVENT 0, OCCLUSION 1, TIMESTAMP 2, TIMESTAMP_DISJOINT 3, PIPELINE_STATISTICS 4, OCCLUSION_PREDICATE 5
const isOcclusion = (q) => q.type === 1 || q.type === 5;
function beginOcclusionInPass() {
	const q = occlusion.active;
	if (!q || !pass || occlusion.passSlot >= 0) return;
	if (occlusion.next >= occlusion.capacity) { logOnce('qfull', 'occlusion query set exhausted'); return; }
	occlusion.passSlot = occlusion.next++;
	q.slots.push(occlusion.passSlot);
	pass.beginOcclusionQuery(occlusion.passSlot);
}
function endOcclusionInPass() {
	if (pass && occlusion.passSlot >= 0) { pass.endOcclusionQuery(); occlusion.passSlot = -1; }
}
function beginQuery(id) {
	const q = queries.get(id);
	if (!q || !isOcclusion(q)) return;
	q.slots = [];
	occlusion.active = q;
	beginOcclusionInPass();
}
function endQuery(id, seq) {
	const q = queries.get(id);
	if (!q) return;
	q.seq = seq;
	if (isOcclusion(q)) {
		if (occlusion.active === q) { endOcclusionInPass(); occlusion.active = null; }
		pendingResolve.push({ q, seq, slots: q.slots });
		q.slots = [];
	} else {
		pendingEvents.push({ q, seq, time: BigInt(Math.round(performance.now() * 1e6)) });
	}
}
// Staging buffers that are created and dropped all the time (readbacks, occlusion resolves) are kept per (usage, size) and reused: createBuffer/destroy per use cost more than
// the copy. At most 4 per kind.
const bufferPool = new Map();
function pooledBuffer(size, usage) {
	const l = bufferPool.get(usage * 4294967296 + size);
	return l && l.length ? l.pop() : device.createBuffer({ size, usage });
}
function releaseBuffer(b, size, usage) {
	const k = usage * 4294967296 + size;
	let l = bufferPool.get(k);
	if (!l) bufferPool.set(k, l = []);
	if (l.length < 4) l.push(b); else b.destroy();
}
// Occlusion queries ended since the last submit are resolved by commands recorded at the end of the encoder being submitted (they had a command buffer and two new buffers of
// their own per submit). A query's slots are consecutive (one active query at a time, slots taken in order, the wrap only happens with no query active): one resolve per query,
// its 8-byte results packed from a 256-aligned offset.
function recordResolves() {
	const list = pendingResolve.splice(0);
	const layout = [];
	let bytes = 0;
	for (const r of list) {
		const k = r.slots.length;
		if (!k) { queryStore(r.q, 0, r.seq); continue; }
		const s0 = r.slots[0];
		let consecutive = true;
		for (let i = 1; i < k; i++) if (r.slots[i] !== s0 + i) { consecutive = false; break; }
		layout.push(r, bytes, consecutive);
		bytes += consecutive ? Math.ceil(k * 8 / 256) * 256 : k * 256;
	}
	if (occlusion.next > occlusion.capacity - 256 && !occlusion.active) occlusion.next = 0;		// slots are reusable once resolved (the resolves are recorded before any later pass)
	if (!bytes) return null;
	let size = 256;
	while (size < bytes) size *= 2;
	const RU = GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, MU = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ;
	const rb = pooledBuffer(size, RU), map = pooledBuffer(size, MU);
	const enc = getEncoder();
	for (let j = 0; j < layout.length; j += 3) {
		const r = layout[j], at = layout[j + 1];
		if (layout[j + 2]) enc.resolveQuerySet(occlusion.set, r.slots[0], r.slots.length, rb, at);
		else for (let i = 0; i < r.slots.length; i++) enc.resolveQuerySet(occlusion.set, r.slots[i], 1, rb, at + i * 256);
	}
	enc.copyBufferToBuffer(rb, 0, map, 0, bytes);
	return { layout, rb, map, size, RU, MU };
}
function mapResolves(res) {
	res.map.mapAsync(GPUMapMode.READ).then(() => {
		const v = new BigUint64Array(res.map.getMappedRange());
		const L = res.layout;
		for (let j = 0; j < L.length; j += 3) {
			const r = L[j], base = L[j + 1] / 8, step = L[j + 2] ? 1 : 32;
			let sum = 0n;
			for (let i = 0; i < r.slots.length; i++) sum += v[base + i * step];
			queryStore(r.q, sum !== 0n ? OCCLUSION_VISIBLE_COUNT : 0n, r.seq);
		}
		res.map.unmap();
		releaseBuffer(res.map, res.size, res.MU); releaseBuffer(res.rb, res.size, res.RU);
	}, () => { res.map.destroy(); res.rb.destroy(); });
}
// after a submit: complete events once the GPU has caught up
function onSubmitted() {
	if (pendingEvents.length) {
		const evs = pendingEvents.splice(0);
		device.queue.onSubmittedWorkDone().then(() => { for (const e of evs) queryStore(e.q, e.q.type === 2 ? e.time : 1, e.seq); });
	}
}

// ---- UAV counters (append/consume/counter buffers): vkd3d gives them a separate storage buffer; one per D3D buffer ------------------------
function counterBuffer(bufObj) {
	if (!bufObj.counter) bufObj.counter = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
	return bufObj.counter;
}
// Append/consume counter resets (D3D: initial counts in SetUnorderedAccessViews) happen at their place in the command stream: the value goes into its own slot of counterSrc
// (queue.writeBuffer lands before the command buffer submitted afterwards) and a copy into the counter is recorded, so earlier dispatches/draws still see the old value without a
// submit (one per reset before: 6-11 per frame in some scenes). Slots are reused after the next submit.
const COUNTER_SLOTS = 1024, counterVal = new Uint32Array(1);
let counterSrc = null, counterSlot = 0;
function setUavCounter(uavId, value) {
	const uav = objs.get(uavId), buf = uav && uav.isBuf ? objs.get(uav.res) : null;
	if (!buf) return;
	if (!counterSrc) counterSrc = device.createBuffer({ size: COUNTER_SLOTS * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
	if (counterSlot >= COUNTER_SLOTS) flush('uav counter');		// resets counterSlot
	const slot = counterSlot++;
	counterVal[0] = value >>> 0;
	device.queue.writeBuffer(counterSrc, slot * 4, counterVal);
	endPass();
	getEncoder().copyBufferToBuffer(counterSrc, slot * 4, counterBuffer(buf), 0, 4);
	usedInEncoder.add(buf);
}
const debugCounters = isNode ? +(process.env.WGPU_DEBUG_COUNTERS || 0) : 0;
let counterLogged = 0, indirectDraws = 0;
async function logCounter(uavId) {
	const uav = objs.get(uavId), buf = uav && uav.isBuf ? objs.get(uav.res) : null;
	if (!buf || !buf.counter) { logLine('counter of uav ' + uavId + ': none'); return; }
	flush();
	const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf.counter, 0, rb, 0, 16);
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	logLine('counter of uav ' + uavId + ' (buffer ' + uav.res + ') = ' + new Uint32Array(rb.getMappedRange())[0] + '; indirect draws so far ' + indirectDraws);
	rb.unmap(); rb.destroy();
}
function copyCounter(dstId, offset, uavId) {
	const dst = objs.get(dstId), uav = objs.get(uavId), src = uav && uav.isBuf ? objs.get(uav.res) : null;
	if (!dst || !dst.gpu || !src) return;
	endPass();
	getEncoder().copyBufferToBuffer(counterBuffer(src), 0, dst.gpu, (dst.base || 0) + offset, 4);
	usedInEncoder.add(dst); usedInEncoder.add(src);
}

// ---- compute --------------------------------------------------------------------------------------------------------------------------
const computeCache = new Map();
function computePipelineFor(csObj, prog) {
	// the WGSL declares typed storage textures with a format guessed from the component count; the pipeline needs the real one
	const subs = [];
	for (const b of prog.groupBindings[0] || []) {
		if (b.kind !== 'storage-texture') continue;
		const uav = S.uav[2][b.binding - 160] ? objs.get(S.uav[2][b.binding - 160]) : null;
		const t = uav && !uav.isBuf ? objs.get(uav.res) : null;
		if (t && t.format !== b.format) subs.push([b.binding, b.format, t.format]);
	}
	const key = csObj.hash + '|' + subs.join(';');
	let pl = computeCache.get(key);
	if (pl !== undefined) return pl;
	let module = prog.module, bindings = prog.info.bindings;
	if (subs.length) {
		let text = prog.text;
		for (const [binding, from, to] of subs) text = text.replace(new RegExp('(@binding\\(' + binding + 'u?\\)\\s*var\\s+\\w+\\s*:\\s*texture_storage_\\w+<)' + from), '$1' + to);
		module = device.createShaderModule({ code: text, label: prog.label + ' [uav formats]' });
		bindings = parseWgsl(text).bindings;
	}
	const entries = bindings.filter((b) => b.group === 0).map((b) => layoutEntry(b, 2));
	const layout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
	try { pl = device.createComputePipeline({ layout, compute: { module, entryPoint: 'main' }, label: prog.label }); }
	catch (e) { logLine('compute pipeline failed (' + prog.label + '): ' + e.message); pl = null; }
	computeCache.set(key, { pl, bgl: pl ? pl.getBindGroupLayout(0) : null, bindings });
	return computeCache.get(key);
}
let dispatchCount = 0, setCsLogged = 0;
const debugCs = isNode ? +(process.env.WGPU_DEBUG_CS || 0) : 0, debugCsN = debugCs;
let debugCsProbe = false;
function doDispatch(x, y, z) {
	const cs = S.shader[2] ? objs.get(S.shader[2]) : null;
	if (!cs) { skippedDraws++; logOnce('dispatch-nocs', 'Dispatch with no compute shader bound'); return; }
	const prog = shaderProgram(cs);
	if (!prog) { skippedDraws++; logOnce('dispatch-noprog' + cs.hash, 'Dispatch skipped: compute shader ' + cs.hash + ' has no WGSL'); return; }
	prepareDepthProxies(prog, 2);
	endPass();
	const cp = computePipelineFor(cs, prog);
	if (!cp || !cp.pl) { skippedDraws++; logOnce('dispatch-nopl' + prog.label, 'Dispatch skipped: no compute pipeline for ' + prog.label); return; }
	// the program view with the pipeline's bindings is made once per pipeline: a new object per dispatch defeated the per-program pack cache (constants re-packed every time)
	const cprog = cp.prog || (cp.prog = { ...prog, groupBindings: { 0: cp.bindings.filter((b) => b.group === 0).sort((a, b) => a.binding - b.binding) }, packEnts: undefined, uid: 0, fast: undefined, idSrc: undefined, bgls: [] });
	const g0 = stageBindGroup(2, cprog, 0, cp.bgl);
	if (!g0) { skippedDraws++; logOnce('dispatch-nobg' + prog.label, 'Dispatch skipped: bind group failed for ' + prog.label); return; }
	const cpass = getEncoder().beginComputePass();
	cpass.setPipeline(cp.pl);
	setBG(cpass, 0, g0);
	cpass.dispatchWorkgroups(x, y, z);
	cpass.end();
	dispatchCount++;
	hangCur.disp++;
	if (x * y * z > hangCur.maxGroups) { hangCur.maxGroups = x * y * z; hangCur.maxCs = prog.label + ' ' + x + 'x' + y + 'x' + z; }
	if (debugCs && dispatchCount <= debugCsN) {
		const info = ['DISPATCH #' + dispatchCount + ' ' + prog.label + ' ' + x + 'x' + y + 'x' + z];
		for (let i = 0; i < 16; i++) { const sid = S.srv[2][i], srv = sid ? objs.get(sid) : null, t = srv && !srv.isBuf ? objs.get(srv.res) : null; if (t) info.push('  srv t' + i + ' ' + t.format + ' ' + t.desc.size.width + 'x' + t.desc.size.height + ' res ' + srv.res); else if (srv && srv.isBuf) info.push('  srv t' + i + ' buffer ' + srv.res); }
		for (let i = 0; i < 8; i++) { const uid = S.uav[2][i], u = uid ? objs.get(uid) : null; if (u) { const t = objs.get(u.res); info.push('  uav u' + i + (u.isBuf ? ' buffer' : ' ' + (t ? t.format + ' ' + t.desc.size.width + 'x' + t.desc.size.height : '?')) + ' res ' + u.res); } }
		logLine(info.join('\n'));
		debugCsProbe = true;
	}
}

let zeroSrc = null;		// never written: WebGPU buffers start zeroed
const TEXEL_BYTES = { 'r8unorm': 1, 'rg8unorm': 2, 'rgba8unorm': 4, 'bgra8unorm': 4, 'r16float': 2, 'rg16float': 4, 'rgba16float': 8, 'rgba16unorm': 8, 'r32float': 4, 'r32uint': 4, 'r32sint': 4, 'rg32float': 8, 'rgba32float': 16, 'rgba32uint': 16, 'rgba8uint': 4, 'rg11b10ufloat': 4, 'rgb10a2unorm': 4 };
function clearUav(id, isFloat, values) {
	const uav = objs.get(id);
	if (!uav) return;
	if (uav.isBuf) {
		const buf = objs.get(uav.res);
		if (!buf || !buf.gpu) return;
		if (usedInEncoder.has(buf)) { /* ordering: recorded commands are in the same encoder */ }
		endPass();
		if (!(values[0] | values[1] | values[2] | values[3])) getEncoder().clearBuffer(buf.gpu);
		else { flush('uav clear'); const n = buf.bytes >> 2, a = new Uint32Array(n); for (let i = 0; i < n; i++) a[i] = values[i & 3]; device.queue.writeBuffer(buf.gpu, 0, a); }
		usedInEncoder.add(buf);
		return;
	}
	const t = objs.get(uav.res);
	if (!t) return;
	const bpt = TEXEL_BYTES[t.format];
	if (!bpt) { logOnce('clearuav' + t.format, 'ClearUnorderedAccessView: texture format ' + t.format + ' not supported'); return; }
	const mip = uav.a, w = Math.max(1, t.desc.size.width >> mip), h = Math.max(1, t.desc.size.height >> mip);
	const layers = t.desc.dimension === '3d' ? Math.max(1, t.desc.size.depthOrArrayLayers >> mip) : t.desc.size.depthOrArrayLayers;
	if (!(values[0] | values[1] | values[2] | values[3])) {
		// zero: a copy from a buffer that stays zero, recorded in order (no submit, no texture-sized array per clear)
		const bpr = Math.ceil(w * bpt / 256) * 256, need = bpr * h;
		if (!zeroSrc || zeroSrc.size < need) zeroSrc = device.createBuffer({ size: Math.max(need, 1 << 20), usage: GPUBufferUsage.COPY_SRC });
		endPass();
		const enc = getEncoder();
		for (let l = 0; l < layers; l++) enc.copyBufferToTexture({ buffer: zeroSrc, bytesPerRow: bpr, rowsPerImage: h }, { texture: t.tex, mipLevel: mip, origin: { x: 0, y: 0, z: l } }, { width: w, height: h, depthOrArrayLayers: 1 });
		usedInEncoder.add(t); markColorDirty(t);
		return;
	}
	flush('uav clear');
	const data = new Uint8Array(w * h * bpt);
	if (values[0] | values[1] | values[2] | values[3]) {
		const dv = new DataView(data.buffer);
		for (let i = 0; i < w * h; i++) for (let c = 0; c < bpt / 4; c++) dv.setUint32(i * bpt + c * 4, values[c & 3], true);
	}
	for (let l = 0; l < layers; l++) device.queue.writeTexture({ texture: t.tex, mipLevel: mip, origin: { x: 0, y: 0, z: l } }, data, { bytesPerRow: w * bpt, rowsPerImage: h }, { width: w, height: h, depthOrArrayLayers: 1 });
}

// ---- mip generation and readback ------------------------------------------------------------------------------------------------------
const mipPipelines = new Map();
let mipSampler = null;
function generateMips(srvId) {
	const srv = objs.get(srvId), t = srv ? objs.get(srv.res) : null;
	if (!t || t.kind !== 'texture' || t.desc.mipLevelCount < 2) return;
	const fmt = t.format;
	if (isDepth(fmt) || fmt.startsWith('bc') || t.desc.dimension === '3d') { logOnce('mips' + fmt, 'GenerateMips: unsupported texture format/dimension ' + fmt + ' ' + t.desc.dimension); return; }
	endPass();
	let pl = mipPipelines.get(fmt);
	if (!pl) {
		const module = device.createShaderModule({ code: `@group(0) @binding(0) var src: texture_2d<f32>;
			@group(0) @binding(1) var smp: sampler;
			@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { var p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3)); return vec4f(p[i], 0, 1); }
			@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
				let dst = max(vec2f(1.0), floor(vec2f(textureDimensions(src, 0)) * 0.5));
				return textureSampleLevel(src, smp, pos.xy / dst, 0.0);
			}` });
		pl = device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }] } });
		mipPipelines.set(fmt, pl);
	}
	if (!mipSampler) mipSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
	const enc = getEncoder(), layers = t.desc.size.depthOrArrayLayers;
	if (!t.mipPasses) {		// per texture, made once (GenerateMips runs every frame on some targets, e.g. the reflection map's mip blur)
		t.mipPasses = [];
		for (let layer = 0; layer < layers; layer++) for (let mip = 1; mip < t.desc.mipLevelCount; mip++) {
			const src = t.tex.createView({ dimension: '2d', baseMipLevel: mip - 1, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
			const dst = t.tex.createView({ dimension: '2d', baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
			t.mipPasses.push({ dst, bg: device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: src }, { binding: 1, resource: mipSampler }] }) });
		}
	}
	for (const r of t.mipPasses) {
		const p = enc.beginRenderPass({ colorAttachments: [{ view: r.dst, loadOp: 'clear', storeOp: 'store' }] });
		p.setPipeline(pl);
		p.setBindGroup(0, r.bg);
		p.draw(3);
		p.end();
	}
	usedInEncoder.add(t); markColorDirty(t);
}

function blockInfo(format) {
	if (format.startsWith('bc')) return { bytes: /^bc(1|4)/.test(format) ? 8 : 16, bw: 4, bh: 4 };
	if (/^(r8|stencil8)/.test(format)) return { bytes: 1, bw: 1, bh: 1 };
	if (/^(rg8|r16)/.test(format)) return { bytes: 2, bw: 1, bh: 1 };
	if (/^(rgba16|rg32)/.test(format)) return { bytes: 8, bw: 1, bh: 1 };
	if (/^rgba32/.test(format)) return { bytes: 16, bw: 1, bh: 1 };
	return { bytes: 4, bw: 1, bh: 1 };
}

async function readback(p) {
	// GPU resource -> the CPU storage of a D3D staging resource, written straight into the shared wasm memory
	const src = objs.get(u32[p]);
	const sub = u32[p + 1], hasBox = u32[p + 2];
	const l = u32[p + 3], t = u32[p + 4], f = u32[p + 5], r = u32[p + 6], b = u32[p + 7], bk = u32[p + 8];
	const addr = u32[p + 9] + u32[p + 10] * 4294967296, rowPitch = u32[p + 11], slicePitch = u32[p + 12], isBuf = u32[p + 13], size = u32[p + 14];
	if (!src) return;
	if (opStats) { const k = (isBuf ? 'buffer ' + src.size : src.format + ' ' + src.desc.size.width + 'x' + src.desc.size.height + ' sub ' + sub) + (hasBox ? ' box' : ''); rbKinds.set(k, (rbKinds.get(k) || 0) + 1); }
	// The copy is recorded into the open encoder, after the commands that produce the data, and goes out with the next submit (rbWaiters, flush): the frame's present, or at once
	// when the engine stops producing commands because it waits for this copy (loop, idle). Submitting each readback by itself cost a submit and a split pass apiece.
	if (isBuf) {
		if (!src.gpu) return;
		const n = hasBox ? r - l : Math.min(size, src.size), padded = (n + 3) & ~3;
		const MU = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, rbSize = Math.max(4, padded);
		const rb = pooledBuffer(rbSize, MU);
		endPass();
		getEncoder().copyBufferToBuffer(src.gpu, src.base + (hasBox ? l : 0), rb, 0, rbSize);
		await new Promise((res) => rbWaiters.push(res));		// submitted with the next flush (see rbWaiters)
		await rb.mapAsync(GPUMapMode.READ);
		refreshViews();
		u8.set(new Uint8Array(rb.getMappedRange(), 0, n), addr);
		rb.unmap(); releaseBuffer(rb, rbSize, MU);
		return;
	}
	if (src.kind !== 'texture' || src.desc.sampleCount > 1 || isDepth(src.format)) { logOnce('rbfmt' + src.format, 'readback of ' + src.format + (src.desc.sampleCount > 1 ? ' (multisampled)' : '') + ' not supported'); return; }
	const mips = src.desc.mipLevelCount, mip = sub % mips, layer = Math.floor(sub / mips);
	const mw = Math.max(1, src.desc.size.width >> mip), mh = Math.max(1, src.desc.size.height >> mip);
	const three = src.desc.dimension === '3d', md = three ? Math.max(1, src.desc.size.depthOrArrayLayers >> mip) : 1;
	const bi = blockInfo(src.format);
	const x0 = hasBox ? l : 0, y0 = hasBox ? t : 0, z0 = hasBox ? f : 0;
	const w = hasBox ? r - l : mw, h = hasBox ? b - t : mh, d = hasBox ? bk - f : md;
	const bx = Math.ceil(w / bi.bw), by = Math.ceil(h / bi.bh), rowBytes = bx * bi.bytes, bpr = Math.ceil(rowBytes / 256) * 256;
	const MU = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, rbSize = bpr * by * d;
	const rb = pooledBuffer(rbSize, MU);
	endPass();
	getEncoder().copyTextureToBuffer({ texture: src.tex, mipLevel: mip, origin: { x: x0, y: y0, z: three ? z0 : layer } }, { buffer: rb, bytesPerRow: bpr, rowsPerImage: by },
		{ width: bx * bi.bw, height: by * bi.bh, depthOrArrayLayers: three ? d : 1 });
	await new Promise((res) => rbWaiters.push(res));		// submitted with the next flush (see rbWaiters)
	await rb.mapAsync(GPUMapMode.READ);
	refreshViews();
	const data = new Uint8Array(rb.getMappedRange());
	for (let z = 0; z < d; z++) for (let row = 0; row < by; row++)
		u8.set(data.subarray((z * by + row) * bpr, (z * by + row) * bpr + rowBytes), addr + z * slicePitch + row * rowPitch);
	rb.unmap(); releaseBuffer(rb, rbSize, MU);
}

// ---- clears (own passes) ------------------------------------------------------------------------------------------------------------
// views for clears come from the same per-texture cache as render-target views (a new GPUTextureView per clear before)
function clearView(t, mip, slice) {
	if (t.desc.dimension === '3d') return t.tex.createView({ baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: slice, arrayLayerCount: 1, dimension: '2d' });
	return targetView(t, 0, mip, slice).view;
}
// Clears are folded into the next render pass: a D3D clear becomes that pass's loadOp 'clear' when the pass renders to the cleared subresource, instead of a pass of its own that
// writes the target and a second pass that reads it back in ('load'). The engine clears ~20 targets a frame (G-buffer, depth, lighting): on an integrated GPU each folded clear saves
// a full write and read of the target through shared memory, and a pass. A clear waits only until the next command: a DRAW whose new pass takes it (ensurePass); anything that is
// not a pure state change performs the pending clears first (runCommands, CLEAR_KEEP), in order, as before. ?foldclears=0 turns it off.
const foldClears = isNode ? !process.env.WGPU_NO_FOLDCLEARS : new URLSearchParams(self.location.search).get('foldclears') !== '0';
const pendingClears = [];
function doClearRT(t, mip, slice, value) {
	getEncoder().beginRenderPass({ colorAttachments: [{ view: clearView(t, mip, slice), loadOp: 'clear', storeOp: 'store', clearValue: value }] }).end(); clearPasses++;
}
function doClearDS(t, mip, slice, flags, depth, stencil) {
	const att = { view: clearView(t, mip, slice), depthLoadOp: (flags & 1) ? 'clear' : 'load', depthStoreOp: 'store', depthClearValue: depth };
	if (hasStencil(t.format)) Object.assign(att, { stencilLoadOp: (flags & 2) ? 'clear' : 'load', stencilStoreOp: 'store', stencilClearValue: stencil });
	getEncoder().beginRenderPass({ colorAttachments: [], depthStencilAttachment: att }).end(); clearPasses++;
}
function flushPendingClears() {
	if (!pendingClears.length) return;
	endPass();
	for (const c of pendingClears.splice(0)) {
		if (objs.get(c.id) !== c.t) continue;		// destroyed meanwhile
		if (c.ds) doClearDS(c.t, c.mip, c.slice, c.flags, c.depth, c.stencil); else doClearRT(c.t, c.mip, c.slice, c.value);
	}
}
function pendingClearOf(id, mip, slice, ds) {
	for (let i = 0; i < pendingClears.length; i++) { const c = pendingClears[i]; if (c.id === id && c.mip === mip && c.slice === slice && c.ds === ds) return i; }
	return -1;
}
function clearRT(id, mip, slice, r, g, b, a) {
	const t = objs.get(id);
	if (!t || t.kind !== 'texture') return;
	markColorDirty(t);
	endPass();
	if (!foldClears || t.desc.dimension === '3d') { flushPendingClears(); doClearRT(t, mip, slice, { r, g, b, a }); return; }
	const i = pendingClearOf(id, mip, slice, false);
	if (i >= 0) pendingClears.splice(i, 1);
	pendingClears.push({ ds: false, id, t, mip, slice, value: { r, g, b, a } });
}

function clearDS(id, mip, slice, flags, depth, stencil) {
	const t = objs.get(id);
	if (!t || t.kind !== 'texture') return;
	markDepthDirty(t);
	endPass();
	if (!foldClears || t.desc.dimension === '3d') { flushPendingClears(); doClearDS(t, mip, slice, flags, depth, stencil); return; }
	const i = pendingClearOf(id, mip, slice, true);
	if (i >= 0) {		// a second clear of the same depth target: the aspects it clears take its values, the others keep the first one's
		const c = pendingClears[i];
		if (flags & 1) c.depth = depth;
		if (flags & 2) c.stencil = stencil;
		c.flags |= flags;
		return;
	}
	pendingClears.push({ ds: true, id, t, mip, slice, flags, depth, stencil });
}

// Present: in a browser, blit the back buffer into the canvas; in Node there is no surface (screenshots are explicit).
function makeBlit() {
	const module = device.createShaderModule({ code: `
		@group(0) @binding(0) var src: texture_2d<f32>;
		@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
			var p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
			return vec4f(p[i], 0, 1);
		}
		@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
			return textureLoad(src, vec2i(pos.xy), 0);
		}` });
	blit = device.createRenderPipeline({
		layout: 'auto',
		vertex: { module, entryPoint: 'vs' },
		fragment: { module, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
	});
}


// PNG writer (Node only; used by the headless verification).
function crc32(buf) {
	let c, crc = ~0;
	for (let n = 0; n < buf.length; n++) {
		c = (crc ^ buf[n]) & 0xff;
		for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
		crc = (crc >>> 8) ^ c;
	}
	return ~crc >>> 0;
}
function encodePng(w, h, rgba) {
	const zlib = require('zlib');
	const raw = Buffer.alloc((w * 4 + 1) * h);
	for (let y = 0; y < h; y++) { raw[y * (w * 4 + 1)] = 0; Buffer.from(rgba.buffer, rgba.byteOffset + y * w * 4, w * 4).copy(raw, y * (w * 4 + 1) + 1); }
	const chunk = (type, data) => {
		const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
		const td = Buffer.concat([Buffer.from(type), data]);
		const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
		return Buffer.concat([len, td, crc]);
	};
	const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
	return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}


function readString(w, lenBytes) {
	const start = w * 4;
	return new TextDecoder().decode(u8.slice(start, start + lenBytes));
}

const f16 = new Float32Array(1), u32v = new Uint32Array(f16.buffer);
function halfToFloat(h) {
	const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
	if (e === 0) return s * m * 5.960464477539063e-8;
	if (e === 31) return m ? NaN : s * Infinity;
	return s * Math.pow(2, e - 15) * (1 + m / 1024);
}
const clamp8 = (v) => Math.max(0, Math.min(255, Math.round((v > 0 ? v : 0) * 255)));
// texel -> [r,g,b,a] (0..255) for the formats the debugging dumps understand
const TEXEL = {
	'rgba8unorm': [4, (d, i) => [d[i], d[i + 1], d[i + 2], d[i + 3]]],
	'rgba8unorm-srgb': [4, (d, i) => [d[i], d[i + 1], d[i + 2], d[i + 3]]],
	'bgra8unorm': [4, (d, i) => [d[i + 2], d[i + 1], d[i], d[i + 3]]],
	'bgra8unorm-srgb': [4, (d, i) => [d[i + 2], d[i + 1], d[i], d[i + 3]]],
	'rgba16float': [8, (d, i) => [0, 2, 4, 6].map((o) => clamp8(halfToFloat(d[i + o] | (d[i + o + 1] << 8))))],
	'rgb10a2unorm': [4, (d, i) => { const v = (d[i] | (d[i + 1] << 8) | (d[i + 2] << 16) | (d[i + 3] << 24)) >>> 0; return [(v & 1023) / 1023 * 255, ((v >>> 10) & 1023) / 1023 * 255, ((v >>> 20) & 1023) / 1023 * 255, 255]; }],
	'rg11b10ufloat': [4, (d, i) => { const v = (d[i] | (d[i + 1] << 8) | (d[i + 2] << 16) | (d[i + 3] << 24)) >>> 0; const f11 = (x) => { const e = x >> 6, m = x & 63; return e === 0 ? m / 64 * Math.pow(2, -14) : Math.pow(2, e - 15) * (1 + m / 64); }; const f10 = (x) => { const e = x >> 5, m = x & 31; return e === 0 ? m / 32 * Math.pow(2, -14) : Math.pow(2, e - 15) * (1 + m / 32); }; return [clamp8(f11(v & 2047)), clamp8(f11((v >>> 11) & 2047)), clamp8(f10(v >>> 22)), 255]; }],
	'r32float': [4, (d, i) => { u32v[0] = d[i] | (d[i + 1] << 8) | (d[i + 2] << 16) | (d[i + 3] << 24); const x = clamp8(f16[0]); return [x, x, x, 255]; }],
	'rg16float': [4, (d, i) => [clamp8(halfToFloat(d[i] | (d[i + 1] << 8))), clamp8(halfToFloat(d[i + 2] | (d[i + 3] << 8))), 0, 255]],
	'r8unorm': [1, (d, i) => [d[i], d[i], d[i], 255]],
	'rg8unorm': [2, (d, i) => [d[i], d[i + 1], 0, 255]],
};

async function screenshot(id, path) {
	const t = objs.get(id);
	if (!t || t.kind !== 'texture') { logLine('screenshot: unknown texture ' + id); return; }
	const fmt = TEXEL[t.format];
	if (!fmt || t.desc.sampleCount > 1) { logLine('screenshot: texture ' + id + ' is ' + t.format + (t.desc.sampleCount > 1 ? ' (multisampled)' : ' (format not decoded)')); return; }
	flush();
	const w = t.desc.size.width, h = t.desc.size.height, bpp = fmt[0];
	const bpr = Math.ceil(w * bpp / 256) * 256;
	const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyTextureToBuffer({ texture: t.tex }, { buffer: rb, bytesPerRow: bpr }, { width: w, height: h });
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	const src = new Uint8Array(rb.getMappedRange());
	const out = new Uint8Array(w * h * 4);
	let nonBlack = 0;
	for (let y = 0; y < h; y++) {
		for (let x = 0; x < w; x++) {
			const px = fmt[1](src, y * bpr + x * bpp), d = (y * w + x) * 4;
			out[d] = px[0]; out[d + 1] = px[1]; out[d + 2] = px[2]; out[d + 3] = px[3];
			if (px[0] | px[1] | px[2]) nonBlack++;
		}
	}
	rb.unmap(); rb.destroy();
	if (isNode) require('fs').writeFileSync(path, encodePng(w, h, out));
	else {
		post({ screenshot: { path, w, h, format: t.format, pixels: out } });
		fetch('/shot?name=' + encodeURIComponent(String(path).replace(/^.*[\\/]/, '').replace(/\.png$/, '')) + '&w=' + w + '&h=' + h, { method: 'POST', body: out }).catch(() => {});
	}
	dumpErrors();
	logLine('screenshot ' + path + ' ' + w + 'x' + h + ' ' + t.format + ' non-black ' + nonBlack + '; draws so far ' + drawCount + ', skipped ' + skippedDraws);
}

// ?shotrt=1: the numbers behind a float render target (the lighting buffer is rgba16float; screenshot() clamps to 8 bits, so "white" there only says >= 1): per channel max and the
// mean of the finite texels, how many texels are NaN, +-Inf, above 1 and above 100, and the centre texel. A device that renders the world white shows here whether the lighting
// really produced huge/invalid values or the picture went white later (tone mapping).
const F11 = (x) => { const e = x >> 6, m = x & 63; return e === 0 ? m / 64 * 6.103515625e-5 : e === 31 ? (m ? NaN : Infinity) : Math.pow(2, e - 15) * (1 + m / 64); };
const F10 = (x) => { const e = x >> 5, m = x & 31; return e === 0 ? m / 32 * 6.103515625e-5 : e === 31 ? (m ? NaN : Infinity) : Math.pow(2, e - 15) * (1 + m / 32); };
const FLOAT_STAT_FORMATS = {		// format: [channels, reader(DataView, byte offset, channel)]
	rgba16float: [4, (dv, o, c) => halfToFloat(dv.getUint16(o + c * 2, true))], rg16float: [2, (dv, o, c) => halfToFloat(dv.getUint16(o + c * 2, true))], r16float: [1, (dv, o, c) => halfToFloat(dv.getUint16(o, true))],
	rgba32float: [4, (dv, o, c) => dv.getFloat32(o + c * 4, true)], rg32float: [2, (dv, o, c) => dv.getFloat32(o + c * 4, true)], r32float: [1, (dv, o) => dv.getFloat32(o, true)],
	rg11b10ufloat: [3, (dv, o, c) => { const v = dv.getUint32(o, true); return c === 0 ? F11(v & 2047) : c === 1 ? F11((v >>> 11) & 2047) : F10(v >>> 22); }],
};
const rtListed = new Set();
async function floatStats(id) {
	const t = objs.get(id);
	if (!t || t.kind !== 'texture') return;
	const w = t.desc.size.width, h = t.desc.size.height;
	if (!rtListed.has(id)) { rtListed.add(id); logLine('rt ' + id + ' ' + w + 'x' + h + ' ' + t.format + (t.desc.sampleCount > 1 ? ' x' + t.desc.sampleCount : '')); }
	const fs = FLOAT_STAT_FORMATS[t.format];
	if (!fs || t.desc.sampleCount > 1) return;
	flush();
	const ch = fs[0], read = fs[1], bpp = TEXEL_BYTES[t.format];
	const bpr = Math.ceil(w * bpp / 256) * 256;
	const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyTextureToBuffer({ texture: t.tex }, { buffer: rb, bytesPerRow: bpr }, { width: w, height: h });
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	const range = rb.getMappedRange(), dv = new DataView(range);
	const max = new Array(ch).fill(-Infinity), sum = new Array(ch).fill(0);
	let nan = 0, inf = 0, gt1 = 0, gt100 = 0;
	for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
		const o = y * bpr + x * bpp;
		for (let c = 0; c < ch; c++) {
			const v = read(dv, o, c);
			if (v !== v) { nan++; continue; }
			if (v === Infinity || v === -Infinity) { inf++; continue; }
			sum[c] += v; if (v > max[c]) max[c] = v;
			if (c < 3) { if (v > 1) gt1++; if (v > 100) gt100++; }
		}
	}
	const cx = ((h >> 1) * bpr) + (w >> 1) * bpp, centre = [];
	for (let c = 0; c < ch; c++) centre.push(read(dv, cx, c).toPrecision(4));
	rb.unmap(); rb.destroy();
	const n = w * h;
	logLine('rtstats ' + id + ' ' + w + 'x' + h + ' ' + t.format + ': max ' + max.map((v) => v.toPrecision(4)).join('/') + ', mean ' + sum.map((v) => (v / Math.max(1, n)).toPrecision(4)).join('/') + ', NaN ' + nan + ', Inf ' + inf + ', rgb>1 ' + gt1 + ', rgb>100 ' + gt100 + ' of ' + n + ' texels, centre ' + centre.join('/'));
}
let rtStatsT = 0;

// ?shotrt=1, 30 s after the world's first frame: ONE frame is scanned draw by draw (nanHuntState 2, from present() to the next present()). After every draw into a large HDR target
// (rgba16float / rg11b10ufloat, 600 px or wider) a 64x40 grid of the target is read back and counted for texels with a NaN, an Inf or a value over 1000 in RGB; whenever the count
// of a target changes the draw's shaders are logged. Found on a Chromebook (Intel, Dawn/Vulkan, 2026-10-06): the lighting buffer was ~95 % NaN, which displays as white, and this PC's
// has none - so the first draw that introduces NaN names the shader whose maths differs on that GPU.
let nanHuntState = 0, nanHuntLabel = '', nanHuntLogged = 0, nanHuntScans = 0, nanHuntLastCount = -1, nanHuntPs = null, nanHuntDetails = 0;
const nanHuntPrev = new Map();
const NAN_TEXEL = { r8uint: 1, r8unorm: 1, rg8unorm: 2, rgba8unorm: 4, bgra8unorm: 4, r16float: 2, rg16float: 4, rgba16float: 8, r32float: 4, rg32float: 8, rgba32float: 16, rg11b10ufloat: 4, rgb10a2unorm: 4 };
// One texel of a texture (position given for a target of tw x th, scaled to the texture's size) as text: raw bytes, and decoded floats for the float formats.
async function nanReadTexel(t, x, y, tw, th, mip = 0) {
	const bpp = NAN_TEXEL[t.format];
	if (!bpp || t.desc.sampleCount > 1) return t.format + (t.desc.sampleCount > 1 ? ' (multisampled)' : ' (not readable here)');
	const mw = Math.max(1, t.desc.size.width >> mip), mh = Math.max(1, t.desc.size.height >> mip);
	const sx = Math.min(mw - 1, Math.floor((x + 0.5) * mw / tw)), sy = Math.min(mh - 1, Math.floor((y + 0.5) * mh / th));
	try {
		const rb = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = device.createCommandEncoder();
		enc.copyTextureToBuffer({ texture: t.tex, mipLevel: mip, origin: { x: sx, y: sy } }, { buffer: rb, bytesPerRow: 256 }, { width: 1, height: 1 });
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const dv = new DataView(rb.getMappedRange().slice(0));
		rb.unmap(); rb.destroy();
		const bytes = []; for (let i = 0; i < bpp; i++) bytes.push(dv.getUint8(i));
		const fs = FLOAT_STAT_FORMATS[t.format];
		const vals = fs ? Array.from({ length: fs[0] }, (_, c) => fs[1](dv, 0, c)).map((v) => +v.toPrecision(7)) : null;
		return t.format + ' ' + mw + 'x' + mh + ' mip ' + mip + '/' + t.desc.mipLevelCount + ' @' + sx + ',' + sy + ' bytes ' + bytes.join(',') + (vals ? ' = ' + vals.join(', ') : '');
	} catch (e) { return t.format + ' unreadable: ' + e; }
}
// The pixel shader's inputs for a draw whose output has NaN: every bound texture at the texel (a bad one and a good one), and the constant buffers (as floats).
async function nanDetail(bx, by, gx, gy, tw, th) {
	const lines = ['nanhunt detail for ' + nanHuntLabel + ': bad texel ' + bx + ',' + by + ', good texel ' + gx + ',' + gy];
	for (let i = 0; i < 32; i++) {
		const sid = S.srv[1][i], srv = sid ? objs.get(sid) : null, t = srv && !srv.isBuf ? objs.get(srv.res) : null;
		if (!t || t.kind !== 'texture') continue;
		lines.push('  t' + i + ' res ' + srv.res + ' bad  : ' + await nanReadTexel(t, bx, by, tw, th));
		if (t.desc.mipLevelCount > 1 && FLOAT_STAT_FORMATS[t.format] && t.desc.size.width <= 512) for (let m = 1; m < t.desc.mipLevelCount; m++) lines.push('  t' + i + ' res ' + srv.res + ' centre of mip ' + m + ': ' + await nanReadTexel(t, tw >> 1, th >> 1, tw, th, m));
		if (gx >= 0) lines.push('  t' + i + ' res ' + srv.res + ' good : ' + await nanReadTexel(t, gx, gy, tw, th));
	}
	if (nanHuntPs && nanHuntPs.pack) for (const m of nanHuntPs.pack.members) {
		const c = S.cb[1][m.binding], o = c.buf ? objs.get(c.buf) : null;
		lines.push('  ps cb b' + m.binding + (o && o.shadow ? ' [' + Array.from(new Float32Array(o.shadow.buffer, o.shadow.byteOffset, Math.min(256, o.shadow.length >> 2))).map((x) => +x.toPrecision(6)).join(',') + ']' : ' (no CPU copy)'));
	}
	logLine(lines.join('\n'));
}
async function nanScanAfterDraw() {
	const r = S.rt[0], t = r.tex ? objs.get(r.tex) : null;
	if (!t || drawCount === nanHuntLastCount || t.desc.sampleCount > 1 || (t.format !== 'rgba16float' && t.format !== 'rg11b10ufloat') || t.desc.size.width < 600) return;
	nanHuntLastCount = drawCount;
	if (++nanHuntScans > 900) { nanHuntState = 3; logLine('nanhunt: stopped after 900 scans'); return; }
	const fs = FLOAT_STAT_FORMATS[t.format], read = fs[1], bpp = TEXEL_BYTES[t.format];
	flush();
	const w = t.desc.size.width, h = t.desc.size.height, bpr = Math.ceil(w * bpp / 256) * 256;
	const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyTextureToBuffer({ texture: t.tex }, { buffer: rb, bytesPerRow: bpr }, { width: w, height: h });
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	const dv = new DataView(rb.getMappedRange());
	let bad = 0, firstBad = '', bx = -1, by = -1, gx = -1, gy = -1;
	for (let gj = 0; gj < 40; gj++) for (let gi = 0; gi < 64; gi++) {
		const x = Math.min(w - 1, Math.floor((gi + 0.5) * w / 64)), y = Math.min(h - 1, Math.floor((gj + 0.5) * h / 40)), o = y * bpr + x * bpp;
		let b = false;
		for (let c = 0; c < 3; c++) { const v = read(dv, o, c); if (v !== v || v === Infinity || v === -Infinity || v > 1000 || v < -1000) b = true; }
		if (b) { bad++; if (!firstBad) { firstBad = x + ',' + y; bx = x; by = y; } } else if (gx < 0 && gi > 8 && gj > 8) { gx = x; gy = y; }
	}
	rb.unmap(); rb.destroy();
	const prev = nanHuntPrev.get(r.tex);
	if (bad !== (prev || 0) || prev === undefined) {
		nanHuntPrev.set(r.tex, bad);
		if (nanHuntLogged++ < 100) logLine('nanhunt: ' + nanHuntLabel + ' -> target ' + r.tex + ' ' + w + 'x' + h + ' ' + t.format + ': bad texels ' + (prev === undefined ? 'first look ' : prev + ' -> ') + bad + ' of 2560' + (bad ? ' (first at ' + firstBad + ')' : ''));
		if (bad && !prev && nanHuntDetails < 2) { nanHuntDetails++; try { await nanDetail(bx, by, gx, gy, w, h); } catch (e) { logLine('nanhunt detail failed: ' + e); } }
	}
}

let frameSlotDone = Array(FRAME_SLOTS).fill(null);
let presentCount = 0;
let shotEvery = isNode ? +(process.env.WGPU_SHOT_EVERY || 0) : 0;
const shotPrefix = isNode ? (process.env.WGPU_SHOT_PREFIX || 'D:/wasm_tmp/shot_') : 'present';
const shotAllRt = !isNode && new URLSearchParams(self.location.search).get('shotrt') === '1';		// the page's ?shotrt=1 (with ?shot=N): see present()
let shotAllRtDone = false;
async function present(id) {
	const t = objs.get(id);
	if (t && canvasCtx) {
		endPass();
		// configure() reallocates the canvas's swap-chain textures: only on the first present and when the back buffer size changes (it ran every frame)
		if (!canvasConfigured || canvas.width !== t.desc.size.width || canvas.height !== t.desc.size.height) {
			canvas.width = t.desc.size.width; canvas.height = t.desc.size.height;
			canvasCtx.configure({ device, format: canvasFormat, alphaMode: 'opaque' });
			canvasConfigured = true;
		}
		if (!blit) makeBlit();
		const pass2 = getEncoder().beginRenderPass({ colorAttachments: [{ view: canvasCtx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
		pass2.setPipeline(blit);
		if (!t.blitBG) t.blitBG = device.createBindGroup({ layout: blit.getBindGroupLayout(0), entries: [{ binding: 0, resource: t.tex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }) }] });
		pass2.setBindGroup(0, t.blitBG);
		pass2.draw(3);
		pass2.end();
	}
	// debugging aid: WGPU_SHOT_EVERY=<n> WGPU_SHOT_PREFIX=<path prefix> writes <prefix><presentNumber>.png every n-th present
	presentCount++;
	hangCur.ms = performance.now() - hangCur.t0;
	hangRing.push(hangCur);
	if (hangRing.length > 4) hangRing.shift();
	hangCur = newHangFrame();
	{
		const tn = performance.now();
		if (lastPresentT) {
			const dt = tn - lastPresentT;
			if (dt > frameMax) frameMax = dt;
			frameDts.push(dt);
			if (dt > 25) over25++;
			if (dt > SPIKE_MS) {
				spikeCount++;
				spikes.push({ dt, idle: fr.idle, pipe: fr.pipe, mod: fr.mod, up: fr.up, mb: fr.upBytes / 1048576, wait: fr.wait, flush: fr.flush });
			}
		}
		lastPresentT = tn;
		fr.idle = fr.pipe = fr.mod = fr.up = fr.upBytes = fr.wait = fr.flush = 0;
	}
	{	// every 10 s: frame rate and work per frame (visible in the session log)
		const now = performance.now();
		if (!fpsT0) { fpsT0 = now; fpsCount0 = presentCount; fpsDraw0 = drawCount; }
		else if (now - fpsT0 >= 10000) {
			const fr = presentCount - fpsCount0;
			logLine('fps: ' + (fr * 1000 / (now - fpsT0)).toFixed(1) + ' (' + fr + ' frames, ' + (((drawCount - fpsDraw0) / Math.max(1, fr)) | 0) + ' draws/frame, ' + ((submits - submits0) / Math.max(1, fr)).toFixed(1) + ' submits/frame: ' + ([...flushReasons].sort((a, b) => b[1] - a[1]).map(([k, n]) => k + ' ' + (n / Math.max(1, fr)).toFixed(1)).join(', ') || 'none') + '), draws waiting for a compiling pipeline +' + (pendingSkips - pendingSkips0) + ', validation errors +' + (errorCount - errorCount0) + ', clamped draws +' + (clampedDraws - clampedDraws0) + ', bind groups +' + (bgCreated - bgCreated0) + ' (cache ' + bindGroupCache.size + ', evicted ' + bgEvicted + '), pipelines +' + (pipeCreates - pipeCreates0) + ' (' + pipeMs.toFixed(0) + ' ms), worker busy ' + (busyMs * 100 / Math.max(1, busyMs + idleMs)).toFixed(0) + '% (' + (busyMs / Math.max(1, fr)).toFixed(1) + ' ms/frame)');
			logLine('gpu: CPU probe ' + cpuProbe().toFixed(2) + ' ms (a fixed loop; compare with the title screen value: much larger in play = this worker is short of CPU), waited for the GPU ' + (gpuWaitMs / Math.max(1, fr)).toFixed(1) + ' ms/frame, present submit to GPU done ' + (gpuLatSum / Math.max(1, gpuLatN)).toFixed(1) + ' ms, worker busy ' + (busyMs / Math.max(1, fr)).toFixed(1) + ' ms/frame');		// own line: the fps line is cut by the server's line limit
			gpuWaitMs = gpuLatSum = gpuLatN = 0;
			if (opStats) {
				const rows = [...opT.keys()].filter((i) => opN[i]).sort((a, b) => opT[b] - opT[a]).slice(0, 12);
				logLine('opstats per frame: ' + rows.map((i) => OP_NAME[i] + ' ' + (opT[i] / Math.max(1, fr)).toFixed(2) + ' ms x' + (opN[i] / Math.max(1, fr)).toFixed(0)).join(', '));
				if (rbKinds.size) { logLine('opstats readbacks: ' + [...rbKinds].map(([k, n]) => k + ' x' + (n / Math.max(1, fr)).toFixed(2) + '/frame').join(', ')); rbKinds.clear(); }
				logLine('opstats passes/frame ' + (passCount / Math.max(1, fr)).toFixed(1) + ', clear-only passes/frame ' + (clearPasses / Math.max(1, fr)).toFixed(1)); passCount = clearPasses = 0;
				logLine('opstats DRAW split ms/frame: ' + DRAW_PHASE.map((k, i) => k + ' ' + (drawT[i] / Math.max(1, fr)).toFixed(2)).join(', ') + '; buffer uploads that are WebGPU writes: ' + (gpuWrites / Math.max(1, fr)).toFixed(0) + '/frame'); drawT.fill(0); gpuWrites = 0;
				logLine('opstats bind group paths/frame: ' + BG_PATH.map((k, i) => k + ' ' + (bgPath[i] / Math.max(1, fr)).toFixed(0)).join(', ') + '; created ' + ((bgCreated - bgCreatedOps0) / Math.max(1, fr)).toFixed(1) + ', slow path ' + (bgSlowMs / Math.max(1, fr)).toFixed(2) + ' ms/frame'); bgPath.fill(0); bgSlowMs = 0;
				logLine('opstats setBindGroup/frame: vertex group ' + (bgWhy[0] / Math.max(1, fr)).toFixed(0) + ' new constants only + ' + (bgWhy[1] / Math.max(1, fr)).toFixed(0) + ' new group, pixel group ' + (bgWhy[2] / Math.max(1, fr)).toFixed(0) + ' new constants only + ' + (bgWhy[3] / Math.max(1, fr)).toFixed(0) + ' new group'); bgWhy.fill(0); bgCreatedOps0 = bgCreated;
				logLine('opstats redundant state commands/frame: ' + [18, 19, 20, 21, 22, 23, 24, 25].filter((o) => allN[o]).map((o) => OP_NAME[o] + ' ' + (redN[o] / Math.max(1, fr)).toFixed(0) + '/' + (allN[o] / Math.max(1, fr)).toFixed(0)).join(', ')); redN.fill(0); allN.fill(0);
				logLine('opstats WebGPU calls/frame besides the draws: ' + API_NAME.map((k, i) => k + ' ' + (apiN[i] / Math.max(1, fr)).toFixed(0)).join(', ') + '; buffer arenas ' + arenas.length + ' (' + (arenaBytes >> 20) + ' MB, ' + (arenas.reduce((n, a) => n + a.free.reduce((m, f) => m + f[1], 0), 0) >> 20) + ' MB free in ' + arenas.reduce((n, a) => n + a.free.length, 0) + ' gaps)'); apiN.fill(0);
				opT.fill(0); opN.fill(0);
			}
			busyMs = idleMs = 0; pipeCreates0 = pipeCreates; pipeMs = 0; bgCreated0 = bgCreated; submits0 = submits; flushReasons.clear(); errorCount0 = errorCount; clampedDraws0 = clampedDraws; pendingSkips0 = pendingSkips;
			if (spikeCount || over25) {
				spikes.sort((a, b) => b.dt - a.dt);
				logLine('stutter: ' + over25 + ' frames > 25 ms, ' + spikeCount + ' > ' + SPIKE_MS + ' ms, worst ' + frameMax.toFixed(0) + ' ms; worst frames (ms: worker idle/pipeline/modules/uploads MB/gpu wait/submit): ' +
					spikes.slice(0, 4).map((x) => x.dt.toFixed(0) + ': ' + x.idle.toFixed(0) + '/' + x.pipe.toFixed(0) + '/' + x.mod.toFixed(0) + '/' + x.up.toFixed(0) + ' ' + x.mb.toFixed(1) + 'MB/' + x.wait.toFixed(0) + '/' + x.flush.toFixed(0)).join(' | '));
			}
			if (frameDts.length) {		// frame time percentiles of the window (MULTIPLAYER_PLAN step 2 reads them)
				frameDts.sort((a, b) => a - b);
				const pc = (q) => frameDts[Math.min(frameDts.length - 1, Math.floor(q * frameDts.length))].toFixed(1);
				logLine('frame ms: p50 ' + pc(0.5) + ', p95 ' + pc(0.95) + ', p99 ' + pc(0.99) + ', max ' + frameDts[frameDts.length - 1].toFixed(1) + ' (' + frameDts.length + ' frames)');
			}
			spikes = []; spikeCount = 0; frameMax = 0; over25 = 0; frameDts = [];
			fpsT0 = now; fpsCount0 = presentCount; fpsDraw0 = drawCount;
		}
	}
	if (dbgIdx) {
		Atomics.store(i32, dbgIdx + 1, dbgFrameDraw);
		dbgFrameDraw = 0;
		const now = Date.now();
		if (now - dbgLastPost > 250) {
			dbgLastPost = now;
			if (!dbgChannel) dbgChannel = new BroadcastChannel('game-debug');
			dbgChannel.postMessage({ limit: Atomics.load(i32, dbgIdx), total: Atomics.load(i32, dbgIdx + 1), last: dbgLastLabel });
		}
	}
	if (!isNode) {		// the page's FPS counter (index.html, '=' key): presented frames per second, twice a second
		const tn = performance.now();
		fpsOverlayN++;
		if (!fpsOverlayT) { fpsOverlayT = tn; fpsOverlayN = 0; }
		else if (tn - fpsOverlayT >= 500) {
			if (!fpsChannel) fpsChannel = new BroadcastChannel('game-fps');
			fpsChannel.postMessage({ fps: fpsOverlayN * 1000 / (tn - fpsOverlayT) });
			fpsOverlayN = 0; fpsOverlayT = tn;
		}
	}
	{	// loading progress for the page (phase3/index.html): first frame, then the world. The world starts with the first frame with a real scene (loading screens draw ~10
		// times), but the page drops its title screen only once 1.5 s of frames went by without a draw skipped for a compiling pipeline (60 s at most): the first view
		// needs a few hundred new pipelines, and on a slow GPU process the picture has holes until they are compiled. Node computes it too (the log line) but posts nothing.
		const d = drawCount - lastPresentDraws, now = performance.now();
		lastPresentDraws = drawCount;
		if (!isNode && !progressChannel) progressChannel = { postMessage: (msg) => { try { const c = new BroadcastChannel('game-progress'); c.postMessage(msg); c.close(); } catch (e) {} } };		// send-only (prejs.js postOnce): this loop may not reach its event loop for long
		if (!isNode && presentCount === 1) progressChannel.postMessage({ pct: 76, label: 'First frame' });
		if (!worldSent && (worldSince || d > 300)) {
			if (!worldSince) { worldSince = now; worldSkips0 = pendingSkips; }
			if (pendingSkips !== skipsAtPresent) worldClean = 0; else if (!worldClean) worldClean = now;
			if ((worldClean && now - worldClean >= 1500) || now - worldSince >= 60000) {
				worldSent = true;
				if (jsProfAt && !jsProfStarted) { jsProfStarted = true; setTimeout(jsProfile, jsProfAt * 1000); }
				logLine('world shown: title screen held ' + ((now - worldSince) / 1000).toFixed(1) + ' s for compiling pipelines (' + (pendingSkips - worldSkips0) + ' draws skipped meanwhile, ' + pipelinesPending + ' still compiling); compiled ahead ' + aheadMade + ', used ' + aheadUsed + ', compiled when first drawn ' + pipeCreates + '; shader variants for the inter-stage limit: ' + remapVariants[0] + ' vertex, ' + remapVariants[1] + ' pixel');
				if (!isNode) progressChannel.postMessage({ pct: 100, label: 'Ready', world: true });
			} else if (!isNode && now - worldNoteT >= 1000) { worldNoteT = now; progressChannel.postMessage({ compiling: pipelinesPending }); }
		}
		skipsAtPresent = pendingSkips;
		if (!isNode && now - recipesSaveT >= 20000) { recipesSaveT = now; saveRecipes(); }
	}
	aheadStep();
	// ?shotrt=1 (browser): the world as it is 20 s after its first real frame - the back buffer, then every render target - once, whatever shotEvery says. A slow device presents the world at a few
	// frames per second, so waiting for a multiple of shotEvery took minutes and the tab died first (Chromebook session of 2026-10-06: world from 15:36:05, killed 15:37:15, no dump).
	// And every 10 s from the world's first frame: floatStats() of the float render targets (the picture is cheap, the numbers are what shows why a device renders white).
	if (!isNode && shotAllRt && worldSent && performance.now() - rtStatsT >= 10000) {
		rtStatsT = performance.now();
		let n = 0;
		for (const tid of [...frameStats.rts]) { const tt = objs.get(tid); if (tt && tt.desc.size.width >= 256 && n < 20) { n++; await floatStats(tid); } }
	}
	if (!isNode && shotAllRt) {		// the NaN hunt's frame: from this present to the next
		if (nanHuntState === 2) { nanHuntState = 3; logLine('nanhunt: frame finished, ' + nanHuntScans + ' draws into HDR targets scanned'); }
		else if (nanHuntState === 0 && worldSince && performance.now() - worldSince >= 30000) { nanHuntState = 2; logLine('nanhunt: scanning the next frame draw by draw'); }
	}
	if (!isNode && shotAllRt && !shotAllRtDone && worldSince && performance.now() - worldSince >= 20000) {
		shotAllRtDone = true;
		logLine('shotrt: dumping the world, present ' + presentCount + ', ' + ((performance.now() - worldSince) / 1000).toFixed(1) + ' s after its first frame');
		await screenshot(id, 'world' + String(presentCount).padStart(6, '0') + '.png');
		const rtsCopy = new Set(frameStats.rts); dumpFrameStats(); frameStats.rts = rtsCopy;
		await dumpAllTargets();
	}
	// every shotEvery-th present: draw statistics; with WGPU_SHOT_ALLRT (Node) every render target of that frame, with ?shotrt=1 (browser: posted to the dev server's shots/) once,
	// the first time after the world is shown (diagnosis of a device that renders differently)
	const allRt = isNode ? !!process.env.WGPU_SHOT_ALLRT : (shotAllRt && worldSent && !shotAllRtDone);
	if (shotEvery && t && presentCount % shotEvery === 0) { const rtsCopy = new Set(frameStats.rts); dumpFrameStats(); if (allRt) { shotAllRtDone = true; frameStats.rts = rtsCopy; await dumpAllTargets(); } }
	if (shotEvery && t && presentCount % shotEvery === 0) {
		await screenshot(id, shotPrefix + String(presentCount).padStart(6, '0') + '.png');
		for (const tid of (isNode ? process.env.WGPU_SHOT_TEXS || '' : '').split(',').filter(Boolean)) await screenshot(+tid, shotPrefix + 'tex' + tid + '_' + String(presentCount).padStart(6, '0') + '.png');
	}
	relocateQueued();		// vertex buffers whose stride is now known move into arenas (a copy each, in this frame's last command buffer)
	flush('present');
	const tSubmit = performance.now();
	frameSlotDone[ubo.slot] = device.queue.onSubmittedWorkDone();
	frameSlotDone[ubo.slot].then(() => { gpuLatSum += performance.now() - tSubmit; gpuLatN++; });		// the fps line's "submit to done": large = the GPU is the limit
	ubo.slot = (ubo.slot + 1) % FRAME_SLOTS; ubo.chunk = 0; ubo.off = 0; ubo.frame++;
	const tw0 = performance.now();
	if (frameSlotDone[ubo.slot]) await frameSlotDone[ubo.slot];		// the ring slot we are about to reuse must be idle
	fr.wait += performance.now() - tw0; gpuWaitMs += performance.now() - tw0;
}

// ---- the roadster's jets and ground cloud (OP 48, game/Vehicles/RoadsterFlight.cpp) -------------------------------------------------
// One command a frame while the roadster's thrusters run (and 10 s after, while the cloud fades): the jets' state, the car, the camera,
// the sun, the sky's ambient and the four strongest nearby lights. Drawn into the scene colour target against the scene depth where the
// game draws its particles, so fog, depth of field and tone mapping still come after. See vehicle_src/flyingcar/PARTICLES.md.
//  - jets: no particles. Each jet keeps ~0.6 s of history (nozzle, direction, level, car velocity, one sample a frame); every sample is a
//    parcel of gas that left the nozzle then and has moved since (exit velocity slowed by drag). The plume is drawn as soft tubes between
//    consecutive parcels, integrated in closed form along the view ray (Gaussian profile, 13 degree cone, advected noise for the ragged
//    edge): a burst of the stabiliser becomes a puff that runs down the plume, a rolling car draws spirals.
//  - ground cloud: GPU particles moved by a velocity field summed from simple exact pieces (the jets' flow, an expanding vortex ring over
//    each impact point that rolls the edge up, the car's body pushing gas aside and dragging a wake, ABC-flow turbulence), splatted into a
//    64x64x32 grid of 0.25 m cells around the cloud, lit by one march toward the sun per cell, ray-marched at a quarter of the resolution
//    and upsampled against the scene depth: the cost is the same whether the cloud is far away or fills the screen.
// The game sends nothing for any other vehicle; nothing here runs before the first OP 48.
const RFX_JETS = 12, RFX_HIST = 40, RFX_PARTICLES = 32768, RFX_GX = 64, RFX_GY = 64, RFX_GZ = 32, RFX_CELL = 0.25;
const RFX_SPAWN_RATE = [2600, 2600, 2600, 2600, 600, 600, 600, 600, 700, 700, 700, 700];		// particles per second from a jet at full level hitting the ground at the nozzle
const RFX_TRAIL_RATE = 1800;		// particles per second from each rear boost jet at full level blowing into open air (its vapour trail)
const RFX_LIFE = 8.5;		// a particle's longest life (s): the sim's 5 + 3.5 random (the videos' clouds hang around for several seconds)
// An effect per car (the engine's FxPacket slot: 0 the local player's, 1-3 other roadsters nearby): each has its own particles, grid, textures
// and state; the pipelines, layouts, samplers and noise are shared (RFX_SH). RFX is the car being drawn (rfxFrame and its helpers read it).
const RFX_SH = { ready: false, failed: false };
const RFX_SHARED_KEYS = ['sampClamp', 'sampWrap', 'noise', 'noiseView', 'sim', 'splat', 'resolve', 'lightPass', 'jetLayout', 'jetPipe', 'cloudLayout', 'cloudPipe', 'compLayout', 'compModule', 'compPipes'];
const RFX_CARS = new Map();
const RFX_RETIRE_MS = 20000;		// a car's effect unused this long gives its GPU memory back (~6 MB)
let RFX = null;
const rfxNewCar = () => ({ ready: false, lastT: -1, frame: 0, hist: [], emit: [], head: 0, anchor: null, anchorMass: 0, logged: false, spawnLog: [], live: 0, cell: 0.25, gen: -1, used: 0 });
const RFX_UBO_WORDS = 508;		// Frame below: spawnRange at word 120, emit at 168, jets at 312, live at 408, rings at 412
const RFX_COMMON = `
struct Emitter { pos: vec4f, nrm: vec4f, ring: vec4f };
struct Jet { pos: vec4f, dir: vec4f };
struct Frame {
	viewProj: mat4x4f, invViewProj: mat4x4f,
	cam: vec4f,
	carRight: vec4f, carFwd: vec4f, carUp: vec4f, carPos: vec4f, carVel: vec4f,
	sunDir: vec4f, sunCol: vec4f, ambUp: vec4f, ambDown: vec4f,
	lightPos: array<vec4f, 4>, lightCol: array<vec4f, 4>,
	screen: vec4f, gridMin: vec4f, gridMax: vec4f,
	spawn: vec4u, spawnRange: array<vec4u, ${RFX_JETS}>,
	emit: array<Emitter, ${RFX_JETS}>, jets: array<Jet, ${RFX_JETS}>,
	live: vec4u,		// the particles that can be alive: first slot, count; z: 1 when there is a cloud; w: live vortex rings
	rings: array<vec4f, ${RFX_JETS * 2}>,		// the live vortex rings, packed (ringFlow)
};
@group(0) @binding(0) var<uniform> U: Frame;
fn unproject(ndc: vec3f) -> vec3f { let p = U.invViewProj * vec4f(ndc, 1.0); return p.xyz / p.w; }
fn sceneWorld(pix: vec2i, depth: f32) -> vec3f {
	let uv = (vec2f(pix) + 0.5) * U.screen.zw;
	return unproject(vec3f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth));
}
// distance from the camera to the scene at a pixel; the sky (inverted depth 0: infinitely far) is 1e5 m
fn sceneDistAt(pix: vec2i, depth: f32) -> f32 {
	let uv = (vec2f(pix) + 0.5) * U.screen.zw;
	let p = U.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
	if (abs(p.w) < 1e-6) { return 1e5; }
	return min(distance(p.xyz / p.w, U.cam.xyz), 1e5);
}
fn hg(mu: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5)); }
fn localLight(p: vec3f) -> vec3f {
	var c = vec3f(0.0);
	for (var i = 0; i < 4; i++) {
		let lp = U.lightPos[i];
		if (lp.w <= 0.0) { continue; }
		let d = distance(p, lp.xyz);
		let a = saturate(1.0 - (d * d) / (lp.w * lp.w));
		c += U.lightCol[i].xyz * (a * a);
	}
	return c;
}
fn gridUVW(p: vec3f) -> vec3f { return (p - U.gridMin.xyz) / (U.gridMax.xyz - U.gridMin.xyz); }
fn inGrid(uvw: vec3f) -> bool { return all(uvw >= vec3f(0.0)) && all(uvw <= vec3f(1.0)); }
struct Particle { pa: vec4f, vl: vec4f, gp: vec4f, mi: vec4f };
`;
const RFX_SIM = RFX_COMMON + `
@group(0) @binding(1) var<storage, read_write> P: array<Particle>;
@group(0) @binding(2) var<storage, read_write> B: array<atomic<u32>, 8>;		// the cloud's cell bounds, reset here, grown by the splat
fn hash(u: u32) -> u32 { var x = u; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
fn rnd(s: ptr<function, u32>) -> f32 { *s = hash(*s); return f32(*s >> 8u) / 16777216.0; }
// ABC (Arnold-Beltrami-Childress) flow, two octaves: divergence free, so the gas swirls without bunching up or thinning out
fn abcFlow(p: vec3f, t: f32) -> vec3f {
	let q = p * 1.3 + vec3f(t * 0.21, t * 0.17, t * 0.13);
	let r = p * 3.1 + vec3f(-t * 0.37, t * 0.29, t * 0.41);
	return 0.35 * vec3f(sin(q.z) + cos(q.y), sin(q.x) + cos(q.z), sin(q.y) + cos(q.x))
		+ 0.17 * vec3f(sin(r.z) + cos(r.y), sin(r.x) + cos(r.z), sin(r.y) + cos(r.x));
}
// a vortex ring over each impact point (rings[2k]: centre, radius; rings[2k + 1]: normal, strength; 0.6 m up): the outward sheet rolls up at its
// front and back over. Only the live rings, packed by the CPU (looping over all twelve emitters' structs cost 0.19 ms of the 0.2 ms sim on D3D12)
fn ringFlow(p: vec3f) -> vec3f {
	var u = vec3f(0.0);
	for (var k = 0u; k < U.live.w; k++) {
		let c = U.rings[k * 2u];
		let nr = U.rings[k * 2u + 1u];
		let rel = p - c.xyz;
		let n = nr.xyz;
		let h = dot(rel, n);
		let rad = rel - n * h;
		let r = length(rad);
		if (r > c.w + 3.0 || h > 4.0) { continue; }
		let er = select(vec3f(0.0), rad / max(r, 1e-4), r > 1e-3);
		let dr = r - c.w;
		let dh = h - 0.6;
		let d2 = dr * dr + dh * dh + 0.12;
		u += (nr.w / (6.2831853 * d2)) * (-dh * er + dr * n);
	}
	return u;
}
// gas near a firing jet is pulled in and blown along it (jets punch through the cloud)
fn jetFlow(p: vec3f) -> vec3f {
	var u = vec3f(0.0);
	for (var i = 0; i < ${RFX_JETS}; i++) {
		let j = U.jets[i];
		if (j.pos.w <= 0.01) { continue; }
		let rel = p - j.pos.xyz;
		let s = clamp(dot(rel, j.dir.xyz), 0.0, j.dir.w);
		let off = rel - j.dir.xyz * s;
		let rr = 0.25 + 0.12 * s;
		let d2 = dot(off, off);
		if (d2 > rr * rr * 9.0) { continue; }
		let f = exp(-d2 / (rr * rr)) * j.pos.w;
		u += j.dir.xyz * (14.0 * f) - off * (1.5 * f);
	}
	return u;
}
fn boxSdf(p: vec3f, b: vec3f, r: f32) -> f32 { let q = abs(p) - b + r; return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r; }
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3u) {
	if (gid.x == 0u) {
		for (var k = 0u; k < 3u; k++) { atomicStore(&B[k], 0xffffffffu); atomicStore(&B[k + 3u], 0u); }
	}
	// only the ring's live window: the slots spawned in the last RFX_LIFE seconds (the rest are dead and are not touched)
	if (gid.x >= U.live.y) { return; }
	let N = U.spawn.z;
	let i = (U.live.x + gid.x) % N;
	var pt = P[i];
	let dt = U.carVel.w;
	let t = U.cam.w;
	let rel = (i + N - U.spawn.x) % N;
	if (rel < U.spawn.y) {
		var ei = 0u;
		for (var k = 0u; k < ${RFX_JETS}u; k++) { let sr = U.spawnRange[k]; if (rel >= sr.x && rel < sr.x + sr.y) { ei = sr.z; } }
		let e = U.emit[ei];
		var seed = hash(i * 747796405u + U.spawn.w * 2891336453u);
		if (e.ring.w > 0.5) {
			// the rear boost blowing into open air: a puff where its exhaust has slowed (pos), drifting on with what is left of the gas's speed
			// (nrm.xyz), over the ground under the car (carPos.w)
			let j = vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) - 0.5;
			pt.pa = vec4f(e.pos.xyz + j * 1.3 + e.nrm.xyz * (rnd(&seed) * 0.05), 0.0);
			pt.vl = vec4f(e.nrm.xyz + j * 3.0 + vec3f(0.0, 0.0, 0.4), 5.0 + 3.5 * rnd(&seed));
			pt.gp = vec4f(0.0, 0.0, 1.0, U.carPos.w);
			let lump = rnd(&seed);
			pt.mi = vec4f((0.3 + 1.4 * lump * lump) * (0.7 + 0.6 * e.pos.w), rnd(&seed), 0.0, 0.0);
			P[i] = pt;
			return;
		}
		let n = e.nrm.xyz;
		let tx = normalize(select(cross(n, vec3f(0.0, 0.0, 1.0)), cross(n, vec3f(1.0, 0.0, 0.0)), abs(n.z) > 0.9));
		let ty = cross(n, tx);
		let ang = rnd(&seed) * 6.2831853;
		let rad = sqrt(rnd(&seed)) * 0.35;
		let dirT = tx * cos(ang) + ty * sin(ang);
		let pos = e.pos.xyz + dirT * rad + n * (0.05 + 0.25 * rnd(&seed));
		let speed = (2.5 + 3.5 * rnd(&seed)) * (0.5 + 0.5 * e.pos.w);
		pt.pa = vec4f(pos, 0.0);
		pt.vl = vec4f(dirT * speed + n * (0.3 + 0.9 * rnd(&seed)), 5.0 + 3.5 * rnd(&seed));
		pt.gp = vec4f(n, dot(n, e.pos.xyz));
		let lump = rnd(&seed);
		pt.mi = vec4f((0.25 + 1.5 * lump * lump) * (0.7 + 0.6 * e.pos.w), rnd(&seed), 0.0, 0.0);		// lumpy: a few dense puffs among thin ones; denser the harder it blows
		P[i] = pt;
		return;
	}
	if (pt.pa.w >= pt.vl.w || dt <= 0.0) { return; }
	var p = pt.pa.xyz;
	var v = pt.vl.xyz;
	let age = pt.pa.w;
	v = v * exp(-dt * 2.2);			// its own momentum fades into the still air
	v.z += 1.1 * dt * exp(-age * 0.5);		// lift: the slowed sheet piles up into billows (2-2.5 m in the videos)
	let u = abcFlow(p, t) * smoothstep(0.0, 1.5, age) + ringFlow(p) + jetFlow(p);
	// the car's body: gas is pushed out of it and dragged along behind it
	let cr = p - U.carPos.xyz;
	let lp = vec3f(dot(cr, U.carRight.xyz), dot(cr, U.carFwd.xyz), dot(cr, U.carUp.xyz));
	let hb = vec3f(U.carRight.w, U.carFwd.w, U.carUp.w);
	let sd = boxSdf(lp, hb, 0.3);
	if (sd < 0.9) {
		let e2 = 0.02;
		let g = normalize(vec3f(boxSdf(lp + vec3f(e2, 0.0, 0.0), hb, 0.3) - boxSdf(lp - vec3f(e2, 0.0, 0.0), hb, 0.3),
			boxSdf(lp + vec3f(0.0, e2, 0.0), hb, 0.3) - boxSdf(lp - vec3f(0.0, e2, 0.0), hb, 0.3),
			boxSdf(lp + vec3f(0.0, 0.0, e2), hb, 0.3) - boxSdf(lp - vec3f(0.0, 0.0, e2), hb, 0.3)) + vec3f(1e-6));
		let gw = U.carRight.xyz * g.x + U.carFwd.xyz * g.y + U.carUp.xyz * g.z;
		let cv = U.carVel.xyz;
		v = mix(v, cv, saturate(dt * 6.0 * exp(-max(sd, 0.0) / 0.7)));		// dragged along in its wake
		let vn = dot(v + u - cv, gw);
		if (vn < 0.0) { v -= gw * vn; }
		if (sd < 0.0) { p += gw * (-sd); }
	}
	p += (v + u) * dt;
	let gs = dot(p, pt.gp.xyz) - pt.gp.w;		// the ground it came off
	if (gs < 0.06) {
		p += pt.gp.xyz * (0.06 - gs);
		let vn2 = dot(v, pt.gp.xyz);
		if (vn2 < 0.0) { v -= pt.gp.xyz * vn2; }
		v *= 0.985;
	}
	pt.pa = vec4f(p, age + dt);
	pt.vl = vec4f(v, pt.vl.w);
	P[i] = pt;
}
`;
const RFX_SPLAT = RFX_COMMON + `
@group(0) @binding(1) var<storage, read> P: array<Particle>;
@group(0) @binding(2) var<storage, read_write> G: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> B: array<atomic<u32>, 8>;		// the cloud's cell bounds: min xyz, max xyz (the cloud pass marches only that box)
var<workgroup> wb: array<atomic<u32>, 6>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
	if (li == 0u) {
		for (var k = 0u; k < 3u; k++) { atomicStore(&wb[k], 0xffffffffu); atomicStore(&wb[k + 3u], 0u); }
	}
	workgroupBarrier();
	if (gid.x < U.live.y) {
		let pt = P[(U.live.x + gid.x) % U.spawn.z];
		let age = pt.pa.w;
		let life = pt.vl.w;
		let dens = select(0.0, pt.mi.x * smoothstep(0.0, 0.25, age) * (1.0 - smoothstep(life * 0.65, life, age)), age < life);
		if (dens > 0.002) {
			let g = (pt.pa.xyz - U.gridMin.xyz) / U.gridMin.w - 0.5;
			let b = vec3i(floor(g));
			let f = g - floor(g);
			let dims = vec3i(${RFX_GX}, ${RFX_GY}, ${RFX_GZ});
			let lo = vec3u(clamp(b, vec3i(0), dims - 1));
			let hi = vec3u(clamp(b + 1, vec3i(0), dims - 1));
			for (var k = 0u; k < 3u; k++) { atomicMin(&wb[k], lo[k]); atomicMax(&wb[k + 3u], hi[k]); }
			for (var c = 0; c < 8; c++) {
				let o = vec3i(c & 1, (c >> 1) & 1, (c >> 2) & 1);
				let q = b + o;
				if (any(q < vec3i(0)) || any(q >= dims)) { continue; }
				let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
				atomicAdd(&G[u32(q.x + q.y * ${RFX_GX} + q.z * ${RFX_GX * RFX_GY})], u32(w * dens * 256.0));
			}
		}
	}
	workgroupBarrier();
	if (li == 0u && atomicLoad(&wb[0]) != 0xffffffffu) {
		for (var k = 0u; k < 3u; k++) { atomicMin(&B[k], atomicLoad(&wb[k])); atomicMax(&B[k + 3u], atomicLoad(&wb[k + 3u])); }
	}
}
`;
const RFX_RESOLVE = RFX_COMMON + `
@group(0) @binding(1) var<storage, read> G: array<u32>;
@group(0) @binding(2) var densOut: texture_storage_3d<rgba16float, write>;
fn cell(q: vec3i) -> f32 {
	if (any(q < vec3i(0)) || any(q >= vec3i(${RFX_GX}, ${RFX_GY}, ${RFX_GZ}))) { return 0.0; }
	return f32(G[u32(q.x + q.y * ${RFX_GX} + q.z * ${RFX_GX * RFX_GY})]);
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
	let q = vec3i(gid);
	if (any(q >= vec3i(${RFX_GX}, ${RFX_GY}, ${RFX_GZ}))) { return; }
	var s = 0.0;
	for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
		let w = f32((2 - abs(x)) * (2 - abs(y)) * (2 - abs(z)));
		s += w * cell(q + vec3i(x, y, z));
	} } }
	let c = 0.25 / U.gridMin.w;		// per volume: the grid's cells grow at speed (rfxFrame), the gas in them does not get denser
	textureStore(densOut, q, vec4f(s / (64.0 * 256.0) * c * c * c, 0.0, 0.0, 0.0));
}
`;
const RFX_LIGHT = RFX_COMMON + `
@group(0) @binding(1) var densTex: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var lightOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> G: array<u32>;
fn densAt(p: vec3f) -> f32 { let uvw = gridUVW(p); if (!inGrid(uvw)) { return 0.0; } return textureSampleLevel(densTex, samp, uvw, 0.0).r; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
	if (any(gid >= vec3u(${RFX_GX}, ${RFX_GY}, ${RFX_GZ}))) { return; }
	// the splat grid is read (resolve) by now: zero this cell for the next frame's splat (a clearBuffer here cost 0.19 ms: its copy-state barriers)
	G[gid.x + gid.y * ${RFX_GX}u + gid.z * ${RFX_GX * RFX_GY}u] = 0u;
	let c = U.gridMin.xyz + (vec3f(gid) + 0.5) * U.gridMin.w;
	let k = U.gridMax.w;
	var od = 0.0;
	for (var i = 1; i <= 10; i++) { od += densAt(c + U.sunDir.xyz * (f32(i) * 0.35)) * 0.35; }
	var up = 0.0;
	for (var i = 1; i <= 6; i++) { up += densAt(c + vec3f(0.0, 0.0, f32(i) * 0.4)) * 0.4; }
	textureStore(lightOut, vec3i(gid), vec4f(exp(-od * k * 1.3), exp(-up * k * 0.9), 0.0, 0.0));
}
`;
const RFX_JET_DRAW = RFX_COMMON + `
@group(0) @binding(1) var lightTex: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var noiseTex: texture_3d<f32>;
@group(0) @binding(4) var nsamp: sampler;
@group(0) @binding(5) var depthTex: texture_depth_2d;
struct VO {
	@builtin(position) pos: vec4f,
	@location(0) wp: vec3f,
	@location(1) @interpolate(flat) p0: vec4f,
	@location(2) @interpolate(flat) p1: vec4f,
	@location(3) @interpolate(flat) d: vec4f,
	@location(4) @interpolate(flat) e: vec4f,
	@location(5) @interpolate(flat) lit: vec3f,
	@location(6) @interpolate(flat) sunLit: vec3f,
};
// one segment between two parcels: p = (position, radius), d = (density at each end, age at each end), e = (jet, emission time at each end, 0)
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) p0: vec4f, @location(1) p1: vec4f, @location(2) d: vec4f, @location(3) e: vec4f) -> VO {
	let a = p0.xyz;
	let b = p1.xyz;
	let r = max(p0.w, p1.w) * 2.2;
	let mid = (a + b) * 0.5;
	let toCam = normalize(U.cam.xyz - mid);
	let axis = b - a;
	var side = cross(axis, toCam);
	if (dot(side, side) < 1e-8) { side = cross(vec3f(0.0, 0.0, 1.0), toCam); }
	side = normalize(side);
	let up2 = normalize(cross(toCam, side));
	let hl = abs(dot(axis, up2)) * 0.5 + r;
	let sx = select(-1.0, 1.0, (vi & 1u) == 1u);
	let sy = select(-1.0, 1.0, (vi & 2u) == 2u);
	let wp = mid + up2 * (sy * hl) + side * (sx * r) + toCam * r;
	var o: VO;
	o.pos = U.viewProj * vec4f(wp, 1.0);
	o.wp = wp;
	o.p0 = p0; o.p1 = p1; o.d = d; o.e = e;
	// lighting once per segment: the sun through the cloud (its light grid), the sky, the lights nearby
	let uvw = gridUVW(mid);
	var lt = vec2f(1.0, 1.0);
	if (U.live.z != 0u && inGrid(uvw)) { lt = textureSampleLevel(lightTex, samp, uvw, 0.0).xy; }
	let view = normalize(mid - U.cam.xyz);
	let sun = U.sunCol.xyz * lt.x * (0.25 + 3.0 * hg(dot(view, U.sunDir.xyz), 0.45));
	let amb = mix(U.ambDown.xyz, U.ambUp.xyz, 0.6) * lt.y;
	let age = (d.z + d.w) * 0.5;
	let alb = mix(vec3f(0.36, 0.62, 1.0), vec3f(0.92, 0.94, 0.97), saturate(age / 0.4));		// steel-blue core (THRUSTERS.md 3), whiter as it spreads
	o.lit = alb * (amb + localLight(mid));
	o.sunLit = alb * sun;		// shaded per pixel: the side facing the sun is the bright one (the plume reads as a solid column in daylight)
	return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
	let C = U.cam.xyz;
	let D = normalize(i.wp - C);
	let A = i.p0.xyz;
	let AB = i.p1.xyz - A;
	let c = max(dot(AB, AB), 1e-8);
	let w0 = C - A;
	let b = dot(D, AB);
	let dd = dot(D, w0);
	let ee = dot(AB, w0);
	let den = c - b * b;
	var uc = ee / c;
	if (den > 1e-6 * c) { uc = (ee - b * dd) / den; }
	let u = clamp(uc, 0.0, 1.0);
	let Q = A + AB * u;
	let tr = dot(Q - C, D);
	if (tr < 0.05) { discard; }
	let R = C + D * tr;
	let off = R - Q;
	let dist = length(off);
	let rad = mix(i.p0.w, i.p1.w, u);
	let sig = max(rad * 0.5, 1e-3);
	let len = sqrt(c);
	let sinT = length(cross(D, AB / len));
	let path = min(sig * 2.5066 / max(sinT, 0.05), len + 2.0 * sig);
	// noise that travels with the gas (emission time along the plume): a ragged, flickering edge, a steadier core
	let te = mix(i.e.y, i.e.z, u);
	let q = off * 1.6 + vec3f(0.0, 0.0, te * 4.0) + vec3f(i.e.x * 5.3, i.e.x * 1.7, 0.0);
	let n = textureSampleLevel(noiseTex, nsamp, q * 0.25, 0.0).r * 0.65 + textureSampleLevel(noiseTex, nsamp, q * 0.6 + vec3f(0.37), 0.0).r * 0.35;
	let edge = saturate(dist / (sig * 2.2));
	let modv = mix(0.75 + 0.5 * n, saturate((n - 0.30) * 3.0 + (1.0 - edge) * 0.8), edge);
	var tau = mix(i.d.x, i.d.y, u) * path * exp(-dist * dist / (2.0 * sig * sig)) * modv;
	// behind the scene (half-resolution target: the scene depth of its first full-resolution pixel)
	let full = vec2i(clamp(i.pos.xy * 2.0, vec2f(0.0), U.screen.xy - 1.0));
	tau *= saturate((sceneDistAt(full, textureLoad(depthTex, full, 0)) - tr) / 0.3 + 0.5);
	if (tau <= 1e-4) { discard; }
	let side = select(vec3f(0.0), off / max(dist, 1e-4), dist > 1e-4);
	let shade = 0.45 + 0.55 * saturate(dot(side, U.sunDir.xyz) * 0.5 + 0.5 + 0.35 * (1.0 - edge));
	return vec4f((i.lit + i.sunLit * shade) * tau, tau);
}
`;
const RFX_FULLSCREEN_VS = `
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
	let x = f32((vi << 1u) & 2u);
	let y = f32(vi & 2u);
	return vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
`;
const RFX_CLOUD_DRAW = RFX_COMMON + RFX_FULLSCREEN_VS + `
@group(0) @binding(1) var densTex: texture_3d<f32>;
@group(0) @binding(2) var lightTex: texture_3d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var depthTex: texture_depth_2d;
@group(0) @binding(5) var noiseTex: texture_3d<f32>;
@group(0) @binding(6) var nsamp: sampler;
@group(0) @binding(7) var<storage, read> B: array<u32, 8>;		// the cloud's cell bounds (the splat)
// the grid's 0.25 m cells are smooth: two octaves of value noise (0.7 m and 0.3 m features), rolling slowly upward, carve billows out of
// the cloud's edges (thin gas is eaten away, dense cores stay)
fn detail(p: vec3f) -> f32 {
	let t = U.cam.w;
	let q = p + vec3f(0.0, 0.0, -t * 0.3);
	return textureSampleLevel(noiseTex, nsamp, q * 0.045, 0.0).r * 0.65 + textureSampleLevel(noiseTex, nsamp, q * 0.11 + vec3f(0.5), 0.0).r * 0.35;
}
fn edgeFade(uvw: vec3f) -> f32 { let m = min(min(uvw.x, uvw.y), min(1.0 - uvw.x, 1.0 - uvw.y)); return smoothstep(0.0, 0.08, m) * smoothstep(0.0, 0.05, min(uvw.z, 1.0 - uvw.z)); }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
	let full = vec2i(clamp(pos.xy * 4.0, vec2f(0.0), U.screen.xy - 1.0));
	let C = U.cam.xyz;
	let sd = sceneDistAt(full, textureLoad(depthTex, full, 0));
	let D = normalize(sceneWorld(full, 0.5) - C);
	let inv = 1.0 / select(D, vec3f(1e-6), abs(D) < vec3f(1e-6));
	// the box the gas is in (the splat's cells, grown by the resolve's blur): the march's steps go where the cloud is, not across the whole grid
	if (B[0] > B[3]) { return vec4f(0.0); }
	let bLo = max(U.gridMin.xyz + (vec3f(f32(B[0]), f32(B[1]), f32(B[2])) - 1.0) * U.gridMin.w, U.gridMin.xyz);
	let bHi = min(U.gridMin.xyz + (vec3f(f32(B[3]), f32(B[4]), f32(B[5])) + 2.0) * U.gridMin.w, U.gridMax.xyz);
	let ta = (bLo - C) * inv;
	let tb = (bHi - C) * inv;
	let t0 = max(max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z)), 0.0);
	let t1 = min(min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z)), sd);
	if (t1 <= t0) { return vec4f(0.0); }
	let N = 28;
	let stp = (t1 - t0) / f32(N);
	let jit = fract(52.9829189 * fract(dot(pos.xy, vec2f(0.06711056, 0.00583715))));
	let k = U.gridMax.w;
	let sunPhase = 0.25 + 2.4 * hg(dot(D, U.sunDir.xyz), 0.45);
	var T = 1.0;
	var col = vec3f(0.0);
	for (var s = 0; s < N; s++) {
		let p = C + D * (t0 + (f32(s) + jit) * stp);
		let uvw = gridUVW(p);
		var den = textureSampleLevel(densTex, samp, uvw, 0.0).r * edgeFade(uvw);
		if (den <= 1e-3) { continue; }
		// erosion: noise eats the thin edges into billows, the dense core is left whole
		let er = (1.0 - detail(p)) * 0.6;
		den = max(den - er * (1.0 - saturate(den * 0.5)), 0.0) * 1.35;
		if (den <= 1e-3) { continue; }
		// lighting: the sun through the gas toward it (and, softer, light scattered deeper in), the sky from above through the gas over it,
		// bounce from the ground; the dense parts' sunlit side bright, undersides grey (what makes it read in daylight)
		let lt = textureSampleLevel(lightTex, samp, uvw, 0.0).xy;
		let sunT = lt.x * sunPhase + 0.35 * sqrt(lt.x);
		let powder = 1.0 - 0.5 * exp(-den * k * 0.6);
		let L = vec3f(0.90, 0.92, 0.95) * (U.sunCol.xyz * (sunT * powder) + U.ambUp.xyz * (0.25 + 0.75 * lt.y) + U.ambDown.xyz * 0.6 + localLight(p));
		let a = 1.0 - exp(-den * k * stp);
		col += T * a * L;
		T *= 1.0 - a;
		if (T < 0.02) { break; }
	}
	return vec4f(col, 1.0 - T);
}
`;
const RFX_COMPOSITE = RFX_COMMON + RFX_FULLSCREEN_VS + `
@group(0) @binding(1) var cloudTex: texture_2d<f32>;
@group(0) @binding(2) var jetTex: texture_2d<f32>;
@group(0) @binding(3) var lsamp: sampler;
@group(0) @binding(4) var depthTex: texture_depth_2d;
fn sceneDist(pix: vec2i) -> f32 { return sceneDistAt(pix, textureLoad(depthTex, pix, 0)); }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
	let pix = vec2i(pos.xy);
	let my = sceneDist(pix);
	// the cloud's quarter-resolution texels, weighted by how close their depth is to this pixel's (no halos round the car and kerbs)
	let lowN = vec2i(textureDimensions(cloudTex));
	let lc = pos.xy / 4.0 - 0.5;
	let b0 = floor(lc);
	let f = lc - b0;
	var acc = vec4f(0.0);
	var wsum = 0.0;
	for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
		let q = clamp(vec2i(b0) + vec2i(i, j), vec2i(0), lowN - 1);
		let qd = sceneDist(clamp(q * 4 + 2, vec2i(0), vec2i(U.screen.xy) - 1));		// the pixel that texel marched to (the cloud pass: pos * 4)
		let bw = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
		// tolerant enough that ground sloping away 4 pixels on (at a grazing angle, metres) stays bilinear: only real edges (the car, a kerb) cut
		let w = bw * exp(-abs(qd - my) / (0.15 * my + 0.3)) + 1e-4;
		acc += textureLoad(cloudTex, q, 0) * w;
		wsum += w;
	} }
	let cl = acc / wsum;
	let jet = textureSampleLevel(jetTex, lsamp, pos.xy * U.screen.zw, 0.0);
	let aj = 1.0 - exp(-jet.a);
	let jc = jet.rgb / max(jet.a, 1e-4) * aj;
	return vec4f(cl.rgb + jc * (1.0 - cl.a * 0.5), 1.0 - (1.0 - cl.a) * (1.0 - aj));
}
`;

function rfxInvert(m) {		// 4x4 inverse, column-major (gl-matrix)
	const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
	const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
	const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
	const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
	let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
	if (!det) return null;
	det = 1 / det;
	return [
		(a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det, (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
		(a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det, (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
		(a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det, (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
		(a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det, (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det,
	];
}

// bind group layout entries: [binding, visibility, kind, extra]
function rfxLayout(entries) {
	return device.createBindGroupLayout({ entries: entries.map(([binding, visibility, kind, x]) => {
		const e = { binding, visibility };
		if (kind === 'ubo') e.buffer = { type: 'uniform' };
		else if (kind === 'ro') e.buffer = { type: 'read-only-storage' };
		else if (kind === 'rw') e.buffer = { type: 'storage' };
		else if (kind === 'tex3') e.texture = { sampleType: 'float', viewDimension: '3d' };
		else if (kind === 'tex2') e.texture = { sampleType: 'float', viewDimension: '2d' };
		else if (kind === 'depth') e.texture = { sampleType: 'depth', viewDimension: '2d' };
		else if (kind === 'smp') e.sampler = { type: 'filtering' };
		else if (kind === 'st3') e.storageTexture = { access: 'write-only', format: 'rgba16float', viewDimension: '3d' };
		return e;
	}) });
}

function rfxInit() {		// the shared part: pipelines, layouts, samplers, noise
	const CS = GPUShaderStage.COMPUTE, VS = GPUShaderStage.VERTEX, FS = GPUShaderStage.FRAGMENT;
	const R = RFX_SH;
	// value noise for the plumes' edges: 32^3 random bytes, sampled with trilinear filtering and wrapping
	R.noise = device.createTexture({ size: { width: 32, height: 32, depthOrArrayLayers: 32 }, dimension: '3d', format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: 'rfx noise' });
	const nb = new Uint8Array(32 * 32 * 32);
	let x = 0x9e3779b9;
	for (let i = 0; i < nb.length; i++) { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; nb[i] = x & 255; }
	device.queue.writeTexture({ texture: R.noise }, nb, { bytesPerRow: 32, rowsPerImage: 32 }, { width: 32, height: 32, depthOrArrayLayers: 32 });
	R.noiseView = R.noise.createView();
	R.sampClamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
	R.sampWrap = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });

	const mod = (code, label) => device.createShaderModule({ code, label });
	const compute = (code, label, entries) => {
		const layout = rfxLayout(entries);
		return { layout, pipe: device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module: mod(code, label), entryPoint: 'main' }, label }) };
	};
	R.sim = compute(RFX_SIM, 'rfx sim', [[0, CS, 'ubo'], [1, CS, 'rw'], [2, CS, 'rw']]);
	R.splat = compute(RFX_SPLAT, 'rfx splat', [[0, CS, 'ubo'], [1, CS, 'ro'], [2, CS, 'rw'], [3, CS, 'rw']]);
	R.resolve = compute(RFX_RESOLVE, 'rfx resolve', [[0, CS, 'ubo'], [1, CS, 'ro'], [2, CS, 'st3']]);
	R.lightPass = compute(RFX_LIGHT, 'rfx light', [[0, CS, 'ubo'], [1, CS, 'tex3'], [2, CS, 'smp'], [3, CS, 'st3'], [4, CS, 'rw']]);
	R.jetLayout = rfxLayout([[0, VS | FS, 'ubo'], [1, VS, 'tex3'], [2, VS, 'smp'], [3, FS, 'tex3'], [4, FS, 'smp'], [5, FS, 'depth']]);
	const jm = mod(RFX_JET_DRAW, 'rfx jets');
	const attr = (loc) => ({ shaderLocation: loc, offset: loc * 16, format: 'float32x4' });
	R.jetPipe = device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [R.jetLayout] }), label: 'rfx jets',
		vertex: { module: jm, entryPoint: 'vs', buffers: [{ arrayStride: 64, stepMode: 'instance', attributes: [attr(0), attr(1), attr(2), attr(3)] }] },
		// max, not add: consecutive segments overlap round their joint (capsules), and the union of a plume's capsules is the plume
		fragment: { module: jm, entryPoint: 'fs', targets: [{ format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'max' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'max' } } }] },
		primitive: { topology: 'triangle-strip' } });
	R.cloudLayout = rfxLayout([[0, FS, 'ubo'], [1, FS, 'tex3'], [2, FS, 'tex3'], [3, FS, 'smp'], [4, FS, 'depth'], [5, FS, 'tex3'], [6, FS, 'smp'], [7, FS, 'ro']]);
	const cm = mod(RFX_CLOUD_DRAW, 'rfx cloud');
	R.cloudPipe = device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [R.cloudLayout] }), label: 'rfx cloud',
		vertex: { module: cm, entryPoint: 'vs' }, fragment: { module: cm, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
	R.compLayout = rfxLayout([[0, FS, 'ubo'], [1, FS, 'tex2'], [2, FS, 'tex2'], [3, FS, 'smp'], [4, FS, 'depth']]);
	R.compModule = mod(RFX_COMPOSITE, 'rfx composite');
	R.compPipes = new Map();		// per scene colour format
	R.ready = true;
	logLine('roadster fx: ready (' + RFX_PARTICLES + ' particles, ' + RFX_GX + 'x' + RFX_GY + 'x' + RFX_GZ + ' grid per car)');
}

// one car's own buffers, textures, bind groups and state (the shared parts are referenced)
function rfxInitCar(R) {
	for (const k of RFX_SHARED_KEYS) R[k] = RFX_SH[k];
	R.ubo = device.createBuffer({ size: RFX_UBO_WORDS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'rfx frame' });
	R.uboData = new ArrayBuffer(RFX_UBO_WORDS * 4);
	R.uf = new Float32Array(R.uboData);
	R.uu = new Uint32Array(R.uboData);
	R.particles = device.createBuffer({ size: RFX_PARTICLES * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'rfx particles' });
	R.grid = device.createBuffer({ size: RFX_GX * RFX_GY * RFX_GZ * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'rfx grid' });
	R.bounds = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE, label: 'rfx cloud bounds' });
	R.segBuf = device.createBuffer({ size: RFX_JETS * RFX_HIST * 64, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: 'rfx jet segments' });
	R.segData = new Float32Array(RFX_JETS * RFX_HIST * 16);
	const tex3 = (label) => device.createTexture({ size: { width: RFX_GX, height: RFX_GY, depthOrArrayLayers: RFX_GZ }, dimension: '3d', format: 'rgba16float',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label });
	R.dens = tex3('rfx density');
	R.light = tex3('rfx light');
	R.densView = R.dens.createView();
	R.lightView = R.light.createView();
	R.bgSim = device.createBindGroup({ layout: R.sim.layout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: { buffer: R.particles } }, { binding: 2, resource: { buffer: R.bounds } }] });
	R.bgSplat = device.createBindGroup({ layout: R.splat.layout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: { buffer: R.particles } }, { binding: 2, resource: { buffer: R.grid } }, { binding: 3, resource: { buffer: R.bounds } }] });
	R.bgResolve = device.createBindGroup({ layout: R.resolve.layout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: { buffer: R.grid } }, { binding: 2, resource: R.densView }] });
	R.bgLight = device.createBindGroup({ layout: R.lightPass.layout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: R.densView }, { binding: 2, resource: R.sampClamp }, { binding: 3, resource: R.lightView }, { binding: 4, resource: { buffer: R.grid } }] });
	for (let j = 0; j < RFX_JETS; j++) { R.hist.push([]); R.emit.push({ x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 1, R: 0.6, gamma: 0, carry: 0, level: 0 }); }
	R.ready = true;
}

function rfxFreeCar(R) {
	for (const k of ['ubo', 'particles', 'grid', 'bounds', 'segBuf', 'dens', 'light', 'jetTex', 'cloudTex']) if (R[k]) R[k].destroy();
}

function rfxCompositePipe(format) {
	let p = RFX.compPipes.get(format);
	if (!p) {
		p = device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [RFX.compLayout] }), label: 'rfx composite ' + format,
			vertex: { module: RFX.compModule, entryPoint: 'vs' },
			fragment: { module: RFX.compModule, entryPoint: 'fs', targets: [{ format, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } }] },
			primitive: { topology: 'triangle-list' } });
		RFX.compPipes.set(format, p);
	}
	return p;
}

function rfxTargets(w, h) {
	const R = RFX;
	if (R.w === w && R.h === h) return;
	if (R.jetTex) { R.jetTex.destroy(); R.cloudTex.destroy(); }
	R.w = w; R.h = h;
	const mk = (tw, th, label) => device.createTexture({ size: { width: tw, height: th }, format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, label });
	R.jetTex = mk(Math.max(1, Math.ceil(w / 2)), Math.max(1, Math.ceil(h / 2)), 'rfx jets (half)');
	R.cloudTex = mk(Math.max(1, Math.ceil(w / 4)), Math.max(1, Math.ceil(h / 4)), 'rfx cloud (quarter)');
	R.jetView = R.jetTex.createView();
	R.cloudView = R.cloudTex.createView();
}

// where a parcel of gas that left jet sample `sm` is at time t: exit velocity (car + exhaust) slowed toward still air with a 0.12 s time
// constant, a little lift; it stops where the jet meets the ground (the cloud takes over there). Returns false when there is nothing left.
const rfxParcelOut = { x: 0, y: 0, z: 0, r: 0, d: 0, age: 0 };
function rfxParcel(sm, t) {
	const a = Math.max(0, t - sm.t), tau = 0.12;
	let k = tau * (1 - Math.exp(-a / tau));
	const sp = sm.speed * (0.6 + 0.4 * sm.level);
	let s = sp * k, over = 0;
	if (s > sm.hit) { over = s - sm.hit; k = sm.hit / sp; s = sm.hit; }
	const vx = sm.vx + sm.dx * sp, vy = sm.vy + sm.dy * sp, vz = sm.vz + sm.dz * sp;
	const o = rfxParcelOut;
	o.x = sm.px + vx * k;
	o.y = sm.py + vy * k;
	o.z = sm.pz + vz * k + 0.3 * a * a;
	o.r = 0.07 + 0.115 * s + 0.5 * a + over * 0.6;
	// optical depth across the core: 1.6 at 0.105 m radius, falling as the gas spreads (1 / r), fading with age and past the ground
	// (the square root: a hover's quarter thrust still shows a solid column, as in the videos)
	const tauC = (sm.level > 0.005 ? 10.0 * (0.6 + 0.4 * Math.sqrt(sm.level)) : 0) * 0.105 / o.r * Math.exp(-a / 0.55) * Math.exp(-over / 0.4);
	o.d = tauC / (0.5 * o.r * 2.5066);
	o.age = a;
	return tauC > 0.002;
}

function roadsterFx(p) {
	if (RFX_SH.failed) return;
	const color = objs.get(u32[p]), depth = objs.get(u32[p + 1]);
	if (!color || !depth || color.kind !== 'texture' || depth.kind !== 'texture') return;
	if (color.desc.sampleCount > 1 || depth.desc.sampleCount > 1) { logOnce('rfxmsaa', 'roadster fx: multisampled scene targets are not supported (skipped)'); return; }
	try {
		if (!RFX_SH.ready) rfxInit();
		const slot = Math.round(f32[p + 2 + 21]) & 3, gen = f32[p + 2 + 41];		// FxPacket slot, gen
		let R = RFX_CARS.get(slot);
		if (!R) { R = rfxNewCar(); rfxInitCar(R); RFX_CARS.set(slot, R); }
		if (R.gen !== gen) { R.gen = gen; R.lastT = -1; }		// another car in this slot: start clean
		const now = performance.now();
		R.used = now;
		RFX = R;
		rfxFrame(color, depth, p + 2);
		for (const [k, c] of RFX_CARS) if (now - c.used > RFX_RETIRE_MS) { rfxFreeCar(c); RFX_CARS.delete(k); }
	} catch (e) {
		RFX_SH.failed = true;
		logLine('roadster fx disabled: ' + (e && e.stack || e));
	}
}

function rfxFrame(color, depth, f) {
	const R = RFX, uf = R.uf, uu = R.uu;
	const F = (i) => f32[f + i];
	const t = F(0), dt = Math.min(F(1), 0.1);
	if (R.lastT < 0 || t < R.lastT || t - R.lastT > 2) {		// first frame, or after a pause / reload: start clean
		for (const h of R.hist) h.length = 0;
		for (const e of R.emit) { e.gamma = 0; e.R = 0.6; e.carry = 0; }
		R.anchor = null; R.anchorMass = 0; R.head = 0; R.spawnLog.length = 0; R.live = 0;
		R.clearParticles = true;
	}
	R.lastT = t;
	R.frame++;
	const vp = []; for (let i = 0; i < 16; i++) vp.push(F(2 + i));
	const ivp = rfxInvert(vp);
	if (!ivp) return;
	const cam = [F(18), F(19), F(20)];
	const carPos = [F(34), F(35), F(36)], carVel = [F(38), F(39), F(40)];
	if (!R.logged) {		// the matrix convention, once: the car must project inside the screen with w > 0
		R.logged = true;
		const cw = vp[3] * carPos[0] + vp[7] * carPos[1] + vp[11] * carPos[2] + vp[15];
		const cx = vp[0] * carPos[0] + vp[4] * carPos[1] + vp[8] * carPos[2] + vp[12], cy = vp[1] * carPos[0] + vp[5] * carPos[1] + vp[9] * carPos[2] + vp[13], cz = vp[2] * carPos[0] + vp[6] * carPos[1] + vp[10] * carPos[2] + vp[14];
		logLine('roadster fx: first frame, car ndc ' + (cx / cw).toFixed(2) + ' ' + (cy / cw).toFixed(2) + ' ' + (cz / cw).toFixed(4) + ' w ' + cw.toFixed(2) + ', scene ' + color.format + ' ' + color.desc.size.width + 'x' + color.desc.size.height + ', depth ' + depth.format);
		const v3 = (i) => [F(i), F(i + 1), F(i + 2)].map((x) => x.toFixed(3)).join(' ');
		logLine('roadster fx: sun dir ' + v3(42) + ' colour ' + v3(46) + ', ambient up ' + v3(50) + ' down ' + v3(54) + ', light 0 ' + v3(62) + ' r ' + F(61).toFixed(1));
	}

	// ---- jets: history and the segments between their parcels ----
	let nSeg = 0;
	const seg = R.segData;
	const ujet = 312;
	for (let j = 0; j < RFX_JETS; j++) {
		const b = f + 90 + j * 12;
		const level = f32[b + 6];
		const sm = { t, px: f32[b], py: f32[b + 1], pz: f32[b + 2], dx: f32[b + 3], dy: f32[b + 4], dz: f32[b + 5], level, speed: f32[b + 7], hit: f32[b + 8], vx: carVel[0], vy: carVel[1], vz: carVel[2] };
		const h = R.hist[j];
		if (dt > 0 || !h.length) h.push(sm); else h[h.length - 1] = sm;
		while (h.length > RFX_HIST || (h.length && t - h[0].t > 0.7)) h.shift();
		// for the cloud's flow: the jet as a straight line to where it meets something
		uf[ujet + j * 8] = sm.px; uf[ujet + j * 8 + 1] = sm.py; uf[ujet + j * 8 + 2] = sm.pz; uf[ujet + j * 8 + 3] = level;
		uf[ujet + j * 8 + 4] = sm.dx; uf[ujet + j * 8 + 5] = sm.dy; uf[ujet + j * 8 + 6] = sm.dz; uf[ujet + j * 8 + 7] = Math.min(sm.hit, 5);
		let have = false, prevOk = false, qx = 0, qy = 0, qz = 0, qr = 0, qd = 0, qa = 0, qt = 0;		// the previous parcel
		for (let k = h.length - 1; k >= 0; k--) {		// newest (at the nozzle) first
			const ok = rfxParcel(h[k], t), c = rfxParcelOut, cd = ok ? c.d : 0, ct = h[k].t % 1000;
			if (have && (ok || prevOk)) {
				const o = nSeg * 16;
				seg[o] = qx; seg[o + 1] = qy; seg[o + 2] = qz; seg[o + 3] = qr;
				seg[o + 4] = c.x; seg[o + 5] = c.y; seg[o + 6] = c.z; seg[o + 7] = c.r;
				seg[o + 8] = qd; seg[o + 9] = cd; seg[o + 10] = qa; seg[o + 11] = c.age;
				seg[o + 12] = j; seg[o + 13] = qt; seg[o + 14] = ct; seg[o + 15] = 0;
				nSeg++;
			}
			qx = c.x; qy = c.y; qz = c.z; qr = c.r; qd = cd; qa = c.age; qt = ct;
			have = true; prevOk = ok;
		}
	}

	// ---- the cloud's emitters: where each jet meets the ground, with a vortex ring that grows while it blows ----
	const ue = 168;
	let total = 0;
	const ranges = [];
	let ex = 0, ey = 0, ez = 0, ew = 0;
	for (let j = 0; j < RFX_JETS; j++) {
		const b = f + 90 + j * 12, e = R.emit[j];
		const level = f32[b + 6], hit = f32[b + 8];
		const trail = j >= 8 && level > 0.02 && !(hit < 8);
		if (trail) {
			// the rear boost with nothing in its way: its exhaust slows into a trail of vapour. A puff where the gas is 0.25 s out of the nozzle
			// (rfxParcel's motion: the car's velocity plus the exhaust's, slowed with a 0.12 s time constant), moving on at what is left of that speed
			const sp = f32[b + 7] * (0.6 + 0.4 * level);
			const gx = carVel[0] + f32[b + 3] * sp, gy = carVel[1] + f32[b + 4] * sp, gz = carVel[2] + f32[b + 5] * sp;
			e.x = f32[b] + gx * 0.105; e.y = f32[b + 1] + gy * 0.105; e.z = f32[b + 2] + gz * 0.105;
			e.nx = gx * 0.125; e.ny = gy * 0.125; e.nz = gz * 0.125; e.level = level;
			e.gamma = 0;
			e.carry += RFX_TRAIL_RATE * Math.pow(level, 0.7) * dt;
		} else if (level > 0.02 && hit < 8) {
			const strength = Math.pow(level, 0.7) * (1 - hit / 8.5);		// a hover's light thrust still raises a cloud
			if (e.gamma <= 0) e.R = 0.6;
			e.x = f32[b] + f32[b + 3] * hit; e.y = f32[b + 1] + f32[b + 4] * hit; e.z = f32[b + 2] + f32[b + 5] * hit;
			e.nx = f32[b + 9]; e.ny = f32[b + 10]; e.nz = f32[b + 11]; e.level = level;
			e.R = Math.min(3.5, e.R + dt * 1.6 / (1 + e.R));
			e.gamma += (12 * strength - e.gamma) * Math.min(1, dt * 4);
			e.carry += RFX_SPAWN_RATE[j] * strength * dt;
		} else {
			e.gamma *= Math.exp(-dt / 0.7);
			e.R = Math.min(3.5, e.R + dt * 0.3);
			if (e.gamma < 0.05) e.gamma = 0;
			e.carry = 0; e.level = 0;
		}
		let n = Math.min(Math.floor(e.carry), 4096 - total);
		e.carry -= Math.max(n, 0);
		if (n > 0) { ranges.push([total, n, j]); total += n; ex += e.x * n; ey += e.y * n; ez += e.z * n; ew += n; }
		const o = ue + j * 12;
		uf[o] = e.x; uf[o + 1] = e.y; uf[o + 2] = e.z; uf[o + 3] = e.level;
		uf[o + 4] = e.nx; uf[o + 5] = e.ny; uf[o + 6] = e.nz; uf[o + 7] = e.gamma > 0 ? 1 : 0;
		uf[o + 8] = e.R; uf[o + 9] = e.gamma; uf[o + 10] = 0.6; uf[o + 11] = trail ? 1 : 0;
	}
	// the grid sits round the cloud (where gas came out lately), or round the car when there is none. At speed it forgets faster (a boost's
	// trail is laid along the road: the grid keeps up with the car) and its cells grow, 0.25 m to 0.5 m (16 m to 32 m across), so the trail
	// behind the car stays in it
	const carSpeed = Math.hypot(carVel[0], carVel[1], carVel[2]);
	R.anchorMass *= Math.exp(-dt * (1 + carSpeed / 5) / 2);
	if (ew > 0) {
		const c = [ex / ew, ey / ew, ez / ew];
		if (!R.anchor) R.anchor = c;
		const a = ew / (R.anchorMass + ew);
		for (let k = 0; k < 3; k++) R.anchor[k] += (c[k] - R.anchor[k]) * a;
		R.anchorMass += ew;
	}
	if (!R.anchor || R.anchorMass < 1) R.anchor = [carPos[0], carPos[1], carPos[2] - 0.5];
	R.cell += (Math.min(0.5, Math.max(RFX_CELL, 0.25 + (carSpeed - 8) * 0.015)) - R.cell) * Math.min(1, dt * 2);
	const cell = R.cell;
	const gx = RFX_GX * cell, gy = RFX_GY * cell, gz = RFX_GZ * cell;
	// at speed the grid reaches back along the road more than ahead (the trail is behind)
	const ahead = carSpeed > 1 ? Math.min(carSpeed * 0.3, gx * 0.3) / carSpeed : 0;
	const cx = R.anchor[0] - carVel[0] * ahead, cy = R.anchor[1] - carVel[1] * ahead;
	const gmin = [Math.floor((cx - gx / 2) / cell) * cell, Math.floor((cy - gy / 2) / cell) * cell, Math.floor((R.anchor[2] - 1.5) / cell) * cell];

	// ---- frame uniforms ----
	for (let i = 0; i < 16; i++) { uf[i] = vp[i]; uf[16 + i] = ivp[i]; }
	uf[32] = cam[0]; uf[33] = cam[1]; uf[34] = cam[2]; uf[35] = t % 1000;
	for (let i = 0; i < 4; i++) { uf[36 + i] = F(22 + i); uf[40 + i] = F(26 + i); uf[44 + i] = F(30 + i); }
	uf[48] = carPos[0]; uf[49] = carPos[1]; uf[50] = carPos[2]; uf[51] = F(37);		// w: the ground's height under the car (the trail's puffs settle on it)
	uf[52] = carVel[0]; uf[53] = carVel[1]; uf[54] = carVel[2]; uf[55] = dt;
	for (let i = 0; i < 4; i++) { uf[56 + i] = F(42 + i); uf[60 + i] = F(46 + i); uf[64 + i] = F(50 + i); uf[68 + i] = F(54 + i); }
	for (let k = 0; k < 4; k++) for (let i = 0; i < 4; i++) { uf[72 + k * 4 + i] = F(58 + k * 8 + i); uf[88 + k * 4 + i] = F(62 + k * 8 + i); }
	const W = color.desc.size.width, H = color.desc.size.height;
	uf[104] = W; uf[105] = H; uf[106] = 1 / W; uf[107] = 1 / H;
	uf[108] = gmin[0]; uf[109] = gmin[1]; uf[110] = gmin[2]; uf[111] = cell;
	uf[112] = gmin[0] + gx; uf[113] = gmin[1] + gy; uf[114] = gmin[2] + gz; uf[115] = 2.0;		// w: extinction per unit density
	uu[116] = R.head; uu[117] = total; uu[118] = RFX_PARTICLES; uu[119] = R.frame;
	for (let k = 0; k < RFX_JETS; k++) { const r = ranges[k] || [0, 0, 0]; uu[120 + k * 4] = r[0]; uu[121 + k * 4] = r[1]; uu[122 + k * 4] = r[2]; uu[123 + k * 4] = 0; }
	R.head = (R.head + total) % RFX_PARTICLES;
	// the live window: every slot spawned in the last RFX_LIFE seconds, ending at the head (older ones are dead)
	if (total) R.spawnLog.push([t, total]);
	while (R.spawnLog.length && t - R.spawnLog[0][0] > RFX_LIFE) R.spawnLog.shift();
	R.live = 0;
	for (const s of R.spawnLog) R.live += s[1];
	R.live = Math.min(R.live, RFX_PARTICLES);
	// nothing to draw (no jet, no cloud left): no GPU work at all
	if (!R.live && !nSeg) return;
	let nRing = 0;
	for (const e of R.emit) {
		if (e.gamma <= 0) continue;
		const o = 412 + nRing * 8;
		uf[o] = e.x; uf[o + 1] = e.y; uf[o + 2] = e.z; uf[o + 3] = e.R;
		uf[o + 4] = e.nx; uf[o + 5] = e.ny; uf[o + 6] = e.nz; uf[o + 7] = e.gamma;
		nRing++;
	}
	uu[408] = (R.head + RFX_PARTICLES - R.live) % RFX_PARTICLES; uu[409] = R.live; uu[410] = R.live ? 1 : 0; uu[411] = nRing;
	device.queue.writeBuffer(R.ubo, 0, R.uboData);
	if (nSeg) device.queue.writeBuffer(R.segBuf, 0, seg.buffer, seg.byteOffset, nSeg * 64);

	// ---- GPU work, in the frame's command stream where the game draws its particles ----
	flushPendingClears();
	endPass();
	rfxTargets(W, H);
	const enc = getEncoder();
	usedInEncoder.add(color); usedInEncoder.add(depth);
	if (R.clearParticles) { enc.clearBuffer(R.particles); R.clearParticles = false; }
	let cp;
	if (R.live) {		// the cloud: particles, grid, its light (the jets alone need none of it)
		const groups = Math.ceil(R.live / 128);
		cp = enc.beginComputePass({ label: 'rfx sim' });
		cp.setPipeline(R.sim.pipe); cp.setBindGroup(0, R.bgSim); cp.dispatchWorkgroups(groups);
		cp.end();
		cp = enc.beginComputePass({ label: 'rfx splat' });
		cp.setPipeline(R.splat.pipe); cp.setBindGroup(0, R.bgSplat); cp.dispatchWorkgroups(groups);
		cp.end();
		cp = enc.beginComputePass({ label: 'rfx resolve' });
		cp.setPipeline(R.resolve.pipe); cp.setBindGroup(0, R.bgResolve); cp.dispatchWorkgroups(RFX_GX / 4, RFX_GY / 4, RFX_GZ / 4);
		cp.end();
		cp = enc.beginComputePass({ label: 'rfx light' });
		cp.setPipeline(R.lightPass.pipe); cp.setBindGroup(0, R.bgLight); cp.dispatchWorkgroups(RFX_GX / 4, RFX_GY / 4, RFX_GZ / 4);
		cp.end();
	}
	if (!depth.rfxView || depth.rfxView.tex !== depth.tex) depth.rfxView = { tex: depth.tex, view: depth.tex.createView({ aspect: 'depth-only', dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }) };
	const dv = depth.rfxView.view;
	if (R.bgDepth !== dv || R.bgJetView !== R.jetView) {		// the frame's bind groups: new only when the depth target or the effect's own targets change
		R.bgDepth = dv; R.bgJetView = R.jetView;
		R.jetBG = device.createBindGroup({ layout: R.jetLayout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: R.lightView }, { binding: 2, resource: R.sampClamp }, { binding: 3, resource: R.noiseView }, { binding: 4, resource: R.sampWrap }, { binding: 5, resource: dv }] });
		R.cloudBG = device.createBindGroup({ layout: R.cloudLayout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: R.densView }, { binding: 2, resource: R.lightView }, { binding: 3, resource: R.sampClamp }, { binding: 4, resource: dv }, { binding: 5, resource: R.noiseView }, { binding: 6, resource: R.sampWrap }, { binding: 7, resource: { buffer: R.bounds } }] });
		R.compBG = device.createBindGroup({ layout: R.compLayout, entries: [{ binding: 0, resource: { buffer: R.ubo } }, { binding: 1, resource: R.cloudView }, { binding: 2, resource: R.jetView }, { binding: 3, resource: R.sampClamp }, { binding: 4, resource: dv }] });
	}
	let rp = enc.beginRenderPass({ label: 'rfx jets', colorAttachments: [{ view: R.jetView, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
	if (nSeg) { rp.setPipeline(R.jetPipe); rp.setBindGroup(0, R.jetBG); rp.setVertexBuffer(0, R.segBuf, 0, nSeg * 64); rp.draw(4, nSeg); }
	rp.end();
	rp = enc.beginRenderPass({ label: 'rfx cloud', colorAttachments: [{ view: R.cloudView, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
	if (R.live) { rp.setPipeline(R.cloudPipe); rp.setBindGroup(0, R.cloudBG); rp.draw(3); }
	rp.end();
	const target = targetView(color, 0, 0, 0);
	rp = enc.beginRenderPass({ label: 'rfx composite', colorAttachments: [{ view: target.view, loadOp: 'load', storeOp: 'store' }] });
	rp.setPipeline(rfxCompositePipe(target.format)); rp.setBindGroup(0, R.compBG); rp.draw(3);
	rp.end();
	markColorDirty(color);
}

// ---- command dispatcher ---------------------------------------------------------------------------------------------------------------
function setRange(dst, start, n, src) { for (let i = 0; i < n; i++) dst[start + i] = src(i); }

// Completion callbacks (onSubmittedWorkDone, mapAsync: they complete the engine's frame-latency fence and readbacks) are delivered as macrotasks, but this loop only awaits
// already-resolved promises, so under load it never let the event loop run: fences completed at the next idle gap and the engine polled them for ~25 ms per frame (a flat
// 25 fps with the worker half idle). A MessageChannel round trip is a cheap macrotask boundary.
const yieldChannel = new MessageChannel();
let yieldResolve = null;
yieldChannel.port1.onmessage = () => { const r = yieldResolve; yieldResolve = null; if (r) r(); };
if (yieldChannel.port1.unref) { yieldChannel.port1.unref(); yieldChannel.port2.unref(); }
function yieldTask() { return new Promise((res) => { yieldResolve = res; yieldChannel.port2.postMessage(0); }); }
let sinceYield = 0, executedLocal = 0, lastYieldT = 0;

async function runCommands(tail, head) {
	// executes [tail, head) (byte offsets relative to ringBase); returns the new tail
	while (tail !== head) {
		const base = ringW + (tail >> 2);
		const op = u32[base], n = u32[base + 1];
		if (op === OP.WRAP) { tail = RING_DATA; continue; }
		const p = base + 2;
		if (pendingClears.length && !CLEAR_KEEP[op]) flushPendingClears();
		if (opStats && op >= 18 && op <= 31) noteRedundant(op, p);
		const tOp = opStats ? performance.now() : 0;
		switch (op) {		// numeric labels (OP.* in comments): V8 compiles constant Smi cases to a jump table; `case OP.X` was a chain of property loads and compares per command
		case 0 /* NOP */: case 2 /* INIT */: break;
		case 3 /* CREATE_TEXTURE */: createTexture(u32[p], u32[p + 1], u32[p + 2], u32[p + 3], u32[p + 4], u32[p + 5], u32[p + 6], u32[p + 7], u32[p + 8], u32[p + 9]); break;
		case 4 /* DESTROY_OBJECT */: {
			// the pipeline lookup only has to run again if the object is bound now (a vertex buffer's presence is part of the key; the states and shaders are): streaming destroys
			// objects all the time, and each forced a full lookup on the next draw
			if (isBound(u32[p])) pdirty = true;
			const o = objs.get(u32[p]);
			if (o) {
				if (o.inBG) gEpoch++;		// a cached bind group may hold a view of it
				if (usedInEncoder.has(o)) flush('destroy');
				if (o.tex) { o.tex.destroy(); texBytesAlive -= o.bytes || 0; texCount--; }
				if (o.arena) { arenaFree(o.arena, o.base, o.bytes); bufBytesAlive -= o.bytes || 0; }		// its slot can be reused: work recorded with it was submitted above
				else if (o.gpu) { o.gpu.destroy(); bufBytesAlive -= o.bytes || 0; }
				objs.delete(u32[p]);
			}
			break;
		}
		case 5 /* CLEAR_RT */: clearRT(u32[p], u32[p + 1], u32[p + 2], f32[p + 3], f32[p + 4], f32[p + 5], f32[p + 6]); break;
		case 6 /* CLEAR_DS */: clearDS(u32[p], u32[p + 1], u32[p + 2], u32[p + 3], f32[p + 4], u32[p + 5]); break;
		case 7 /* PRESENT */: await present(u32[p]); refreshViews(); break;
		case 8 /* FENCE */: {
			flush('fence');
			await device.queue.onSubmittedWorkDone();
			refreshViews();
			const addr = u32[p] + u32[p + 1] * 4294967296;
			Atomics.store(i32, w32(addr), u32[p + 2] | 0);
			Atomics.notify(i32, w32(addr));
			break;
		}
		case 9 /* SCREENSHOT */: await screenshot(u32[p], readString(p + 2, u32[p + 1])); refreshViews(); break;
		case 10 /* LOG */: { const text = readString(p + 1, u32[p]); if (text === 'stats') logLine('stats: GPU memory now: textures ' + (texBytesAlive / 1048576 | 0) + ' MB in ' + texCount + ' textures (peak ' + (texBytesPeak / 1048576 | 0) + ' MB), buffers ' + (bufBytesAlive / 1048576 | 0) + ' MB (peak ' + (bufBytesPeak / 1048576 | 0) + ' MB)'); if (text === 'stats') dumpMemBreakdown(); if (text === 'stats') dumpFrameStats(); if (text === 'stats') logLine('stats: draws ' + drawCount + ' (skipped ' + skippedDraws + '), indirect draws ' + indirectDraws + ', dispatches ' + dispatchCount + ', queries ' + queries.size + ', occlusion slots used ' + occlusion.next); else logLine(text); break; }
		case 11 /* CREATE_BUFFER */: createBuffer(u32[p], u32[p + 1], u32[p + 2], u32[p + 3], u32[p + 4]); break;
		case 12 /* UPLOAD_BUFFER */: case 47 /* UPLOAD_BUFFER_NO_OVERWRITE */: {
			// timed only when large (the stutter breakdown): most uploads are small constant-buffer copies, thousands per frame, and two performance.now() each added up
			const sz = u32[p + 2], big = sz >= 65536, t0 = big ? performance.now() : 0;
			uploadBuffer(u32[p], u32[p + 1], sz, (p + 3) * 4, op === 47);
			if (big) fr.up += performance.now() - t0;
			fr.upBytes += sz;
			break;
		}
		case 13 /* UPLOAD_TEXTURE */: { const t0 = performance.now(); fr.upBytes += u32[p + 11]; uploadTexture(u32[p], u32[p + 1], u32[p + 2], u32[p + 3], u32[p + 4], u32[p + 5], u32[p + 6], u32[p + 7], u32[p + 8], u32[p + 9], u32[p + 10], u32[p + 11], (p + 12) * 4); fr.up += performance.now() - t0; break; }
		case 14 /* CREATE_SHADER */: createShader(p, n); break;
		case 15 /* CREATE_LAYOUT */: createLayout(p); break;
		case 16 /* CREATE_STATE */: createState(p, n); break;
		case 17 /* CREATE_SRV */: createSrv(p); break;
		case 18 /* SET_SHADER */: if (u32[p] === 2 && debugCs && (setCsLogged++ < 30)) logLine('SET_SHADER cs -> ' + u32[p + 1] + (objs.get(u32[p + 1]) ? ' (' + objs.get(u32[p + 1]).kind + ' ' + objs.get(u32[p + 1]).hash + ')' : ' (unknown object)'));
			if (S.shader[u32[p]] !== u32[p + 1]) { S.shader[u32[p]] = u32[p + 1]; pdirty = true; } break;
		case 19 /* SET_INPUT_LAYOUT */: if (S.layout !== u32[p]) { S.layout = u32[p]; pdirty = true; } break;
		case 20 /* SET_TOPOLOGY */: if (S.topo !== u32[p]) { S.topo = u32[p]; pdirty = true; } break;
		case 21 /* SET_VERTEX_BUFFERS */: { const s = u32[p], c = u32[p + 1]; for (let i = 0; i < c && s + i < 16; i++) { const v = S.vb[s + i]; const nb = u32[p + 2 + i * 3], ns = u32[p + 3 + i * 3]; if (v.stride !== ns || !v.buf !== !nb) pdirty = true; v.buf = nb; v.stride = ns; v.offset = u32[p + 4 + i * 3]; } break; }
		case 22 /* SET_INDEX_BUFFER */: if (S.ib.fmt !== u32[p + 1] || !S.ib.buf !== !u32[p]) pdirty = true; S.ib.buf = u32[p]; S.ib.fmt = u32[p + 1]; S.ib.offset = u32[p + 2]; break;
		case 23 /* SET_CBUFFERS */: { bindEpoch[u32[p]]++; const st = u32[p], s = u32[p + 1], c = u32[p + 2]; for (let i = 0; i < c && s + i < 16; i++) { const v = S.cb[st][s + i]; v.buf = u32[p + 3 + i * 3]; v.first = u32[p + 4 + i * 3]; v.num = u32[p + 5 + i * 3]; } break; }
		case 24 /* SET_SRVS */: { bindEpoch[u32[p]]++; const st = u32[p], s = u32[p + 1], c = u32[p + 2], dm = depthSlots[st]; for (let i = 0; i < c && s + i < 128; i++) { const id = u32[p + 3 + i], k = s + i; S.srv[st][k] = id; if (id && srvIsDepth(id)) dm[k >> 5] |= 1 << (k & 31); else dm[k >> 5] &= ~(1 << (k & 31)); } break; }
		case 25 /* SET_SAMPLERS */: { bindEpoch[u32[p]]++; const st = u32[p], s = u32[p + 1], c = u32[p + 2]; for (let i = 0; i < c && s + i < 16; i++) S.smp[st][s + i] = u32[p + 3 + i]; break; }
		case 26 /* SET_RENDER_TARGETS */: {
			for (let i = 0; i < 8; i++) { const r = S.rt[i]; r.tex = u32[p + i * 4]; r.mip = u32[p + 1 + i * 4]; r.slice = u32[p + 2 + i * 4]; r.fmt = u32[p + 3 + i * 4]; }
			const q = p + 32, d = S.ds; d.tex = u32[q]; d.mip = u32[q + 1]; d.slice = u32[q + 2]; d.fmt = u32[q + 3]; d.flags = u32[q + 4];
			rtKey = null;
			pdirty = true;
			break;
		}
		case 27 /* SET_BLEND */: { if (S.blend.id !== u32[p]) pdirty = true; const b = S.blend, f = b.factor; b.id = u32[p]; f[0] = f32[p + 1]; f[1] = f32[p + 2]; f[2] = f32[p + 3]; f[3] = f32[p + 4]; b.mask = u32[p + 5]; break; }		// in place: these state ops run between most draws, a new object each time fed the GC
		case 28 /* SET_DEPTH_STENCIL */: if (S.dss.id !== u32[p]) pdirty = true; S.dss.id = u32[p]; S.dss.ref = u32[p + 1]; break;
		case 29 /* SET_RASTER */: if (S.rs !== u32[p]) pdirty = true; S.rs = u32[p]; break;
		case 30 /* SET_VIEWPORTS */: { const c = u32[p], vs = S.viewports; vs.length = c; for (let i = 0; i < c; i++) { const v = vs[i] || (vs[i] = [0, 0, 0, 0, 0, 0]); for (let k = 0; k < 6; k++) v[k] = f32[p + 1 + i * 6 + k]; } break; }
		case 31 /* SET_SCISSORS */: { const c = u32[p], ss = S.scissors; ss.length = c; for (let i = 0; i < c; i++) { const r = ss[i] || (ss[i] = [0, 0, 0, 0]); for (let k = 0; k < 4; k++) r[k] = u32[p + 1 + i * 4 + k]; } break; }
		case 32 /* DRAW */: if (!isNode && !shaderSourcesReady()) { await ensureShaderSources(); refreshViews(); } doDraw(p); if (debugPsProbe) { await probeSmallSrvs(); refreshViews(); } if (debugDraw && drawCount > debugDraw && drawCount <= debugDraw + debugDrawN) { await probeTarget(); refreshViews(); } if (nanHuntState === 2) { await nanScanAfterDraw(); refreshViews(); } break;
		case 33 /* CLEAR_STATE */: resetState(); break;
		case 37 /* CREATE_UAV */: createUav(p); break;
		case 41 /* GENERATE_MIPS */: generateMips(u32[p]); break;
		case 42 /* READBACK */: {		// the copy is recorded now (queue order is kept) and submitted with the next flush; the mapping is awaited without blocking this command loop
			const flagAddr = u32[p + 15] + u32[p + 16] * 4294967296;
			const done = () => { if (flagAddr) { refreshViews(); Atomics.store(i32, w32(flagAddr), 0); Atomics.notify(i32, w32(flagAddr)); } };
			readback(p).catch((e) => logLine('readback failed: ' + (e && e.message || e))).finally(done);
			break;
		}
		case 38 /* SET_UAVS */: { bindEpoch[u32[p]]++; const st = u32[p], s0 = u32[p + 1], c = u32[p + 2]; for (let i = 0; i < c && s0 + i < 8; i++) { S.uav[st][s0 + i] = u32[p + 3 + i]; if (u32[p + 3 + c + i] !== 0xffffffff) setUavCounter(u32[p + 3 + i], u32[p + 3 + c + i]); } break; }
		case 44 /* CREATE_QUERY */: createQuery(u32[p], u32[p + 1], u32[p + 2] + u32[p + 3] * 4294967296); break;
		case 45 /* BEGIN_QUERY */: beginQuery(u32[p]); break;
		case 46 /* END_QUERY */: endQuery(u32[p], u32[p + 1]); break;
		case 43 /* COPY_COUNTER */: copyCounter(u32[p], u32[p + 1], u32[p + 2]); if (debugCounters && counterLogged < debugCounters) { counterLogged++; await logCounter(u32[p + 2]); refreshViews(); } break;
		case 39 /* DISPATCH */: if (!isNode && !shaderSourcesReady()) { await ensureShaderSources(); refreshViews(); } doDispatch(u32[p], u32[p + 1], u32[p + 2]); if (debugCsProbe) { debugCsProbe = false; await probeUavs(); refreshViews(); } break;
		case 40 /* CLEAR_UAV */: clearUav(u32[p], u32[p + 1], [u32[p + 2], u32[p + 3], u32[p + 4], u32[p + 5]]); break;
		case 34 /* COPY_REGION */: copyRegion(u32[p], u32[p + 1], u32[p + 2], u32[p + 3], u32[p + 4], u32[p + 5], u32[p + 6], u32[p + 7], u32[p + 8], u32[p + 9], u32[p + 10], u32[p + 11], u32[p + 12], u32[p + 13]); break;
		case 35 /* COPY_RESOURCE */: copyResource(u32[p], u32[p + 1]); break;
		case 36 /* RESOLVE */: resolve(u32[p], u32[p + 1], u32[p + 2], u32[p + 3]); break;
		case 48 /* ROADSTER_FX */: roadsterFx(p); break;
		default: logLine('unknown opcode ' + op); break;
		}
		if (opStats) { opT[op] += performance.now() - tOp; opN[op]++; }
		executedLocal++;		// published in batches (statistics only): an atomic add per command was measurable at ~25,000 commands per frame
		tail += n * 4 + 8;
		if (++sinceYield >= 512) {
			sinceYield = 0;
			Atomics.add(i32, ringW + 3, executedLocal); executedLocal = 0;
			Atomics.store(i32, ringW + 1, tail);		// let the producers reuse the ring space already consumed
			Atomics.notify(i32, ringW + 1);
			// The event loop gets a turn at most every 2 ms (completion callbacks: fences, readbacks, queries): a MessageChannel round trip per 512 commands was ~50 per frame
			const tn = performance.now();
			if (tn - lastYieldT >= 2) {
				await yieldTask();
				refreshViews();
				lastYieldT = performance.now();
			}
		}
		// The views are refreshed after each await above (another thread may have grown the memory meanwhile), not after every command: the `mem.buffer` getter is a runtime
		// call (~1 % of this worker). Between awaits the commands only touch the ring, which lies inside the views; paths that write to other addresses refresh themselves.
	}
	return tail;
}

async function loop() {
	const hi = ringW, ti = hi + 1;
	let tail = RING_DATA;
	Atomics.store(i32, ti, tail);
	Atomics.store(i32, hi + 2, 1);
	for (;;) {
		refreshViews();
		const head = Atomics.load(i32, hi);
		if (head === tail) {
			if (pendingEvents.length || pendingResolve.length || rbWaiters.length) { flush('idle'); onSubmitted(); }		// nobody is producing: let waiting fences/queries finish
			aheadStep();		// pipelines compiled ahead (while the game loads, the worker is mostly idle)
			const w0 = performance.now();
			// producers only notify while `sleeping` (header word 5) is set (wgpu_backend.cpp Publish): set it, then re-read head so a command published in between is not missed
			Atomics.store(i32, hi + 5, 1);
			if (Atomics.load(i32, hi) !== tail) { Atomics.store(i32, hi + 5, 0); continue; }
			const r = typeof Atomics.waitAsync === 'function' ? Atomics.waitAsync(i32, hi, tail, 100) : null;
			if (r && r.async) await r.value;
			else if (!r) await new Promise((res) => setTimeout(res, 1));
			Atomics.store(i32, hi + 5, 0);
			idleMs += performance.now() - w0; fr.idle += performance.now() - w0;
			continue;
		}
		const b0 = performance.now();
		tail = await runCommands(tail, head);
		if (executedLocal) { Atomics.add(i32, ringW + 3, executedLocal); executedLocal = 0; }
		busyMs += performance.now() - b0;
		refreshViews();
		Atomics.store(i32, ti, tail);
		Atomics.notify(i32, ti);
	}
}

async function start(msg) {
	logLine('start: ring ' + msg.ring + ' size ' + msg.size + ' canvas ' + !!msg.canvas + ' shaders ' + msg.shaderUrl);
	mem = msg.memory;
	if (msg.shaderUrl) shaderUrl = msg.shaderUrl;
	if (!isNode && msg.shotEvery) shotEvery = msg.shotEvery;
	ringBase = msg.ring;
	ringW = w32(ringBase);
	ringSize = msg.size;
	if (msg.dbg) dbgIdx = w32(msg.dbg + 424);		// WasmInputBlock.dbgDrawLimit (platform/input/browser_input_wasm.cpp)
	refreshViews();
	try {
		await initDevice(msg);
	} catch (e) {
		logLine('init failed: ' + (e && e.stack || e));
		Atomics.store(i32, ringW + 2, 2);
		// drain forever so the producers never block
		for (;;) {
			refreshViews();
			const h = Atomics.load(i32, ringW);
			Atomics.store(i32, ringW + 1, h);
			Atomics.notify(i32, ringW + 1);
			await new Promise((res) => setTimeout(res, 5));
		}
	}
	post({ ready: true });
	loadRecipes().catch((e) => logLine('pipeline recipes not loaded: ' + (e && e.message)));
	await loop();
}

if (!isNode) {
	self.addEventListener('error', (e) => logLine('worker error: ' + e.message + ' ' + e.filename + ':' + e.lineno));
	self.addEventListener('unhandledrejection', (e) => logLine('worker rejection: ' + (e.reason && e.reason.stack || e.reason)));
	logLine('worker script loaded');
	self.postMessage({ loaded: true });		// loader.js waits for this before it starts the engine (see there)
}
if (isNode && parentPort) parentPort.on('message', (m) => { start(m); });
else if (!isNode) self.onmessage = (ev) => { start(ev.data); };
if (typeof module !== 'undefined') module.exports = { packUniforms, parseWgsl };
