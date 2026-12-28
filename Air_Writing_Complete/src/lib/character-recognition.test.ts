import { beforeEach, describe, expect, it, vi } from 'vitest';
const runtime=vi.hoisted(()=>({create:vi.fn(),run:vi.fn()}));
vi.mock('onnxruntime-web/wasm',()=>({
  env:{wasm:{}},InferenceSession:{create:runtime.create},
  Tensor:class { constructor(public type: string,public data: Float32Array,public dims: number[]) {} },
}));
const hash='383f7773e5badf7d12ac644124e4a40af80695de639e95b00fbcfb245fddb7da';
beforeEach(()=> {
  vi.resetModules();runtime.create.mockReset().mockResolvedValue({run:runtime.run});
  runtime.run.mockReset().mockResolvedValue({logits:{data:new Float32Array(62)}});
  vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:true,arrayBuffer:async()=>new ArrayBuffer(4)}));
  vi.stubGlobal('crypto',{subtle:{digest:async()=>Uint8Array.from(hash.match(/../g) ?? [],h=>parseInt(h,16)).buffer}});
});
describe('model session and prediction boundary',()=> {
  it('caches one session for concurrent loads and repeated predictions',async()=> {
    const {loadCharacterModel,predictCharacter}=await import('./character-recognition');
    await Promise.all([loadCharacterModel(),loadCharacterModel()]);
    await predictCharacter(new Float32Array(784));await predictCharacter(new Float32Array(784));
    expect(runtime.create).toHaveBeenCalledTimes(1);expect(runtime.run).toHaveBeenCalledTimes(2);
  });
  it('retries after download failure',async()=> {
    vi.mocked(fetch).mockResolvedValueOnce({ok:false} as Response);
    const {loadCharacterModel}=await import('./character-recognition');
    await expect(loadCharacterModel()).rejects.toThrow('downloaded');
    await expect(loadCharacterModel()).resolves.toBeDefined();
  });
  it('rejects model integrity mismatch',async()=> {
    vi.stubGlobal('crypto',{subtle:{digest:async()=>new ArrayBuffer(32)}});
    const {loadCharacterModel}=await import('./character-recognition');
    await expect(loadCharacterModel()).rejects.toThrow('integrity');
    expect(runtime.create).not.toHaveBeenCalled();
  });
  it('rejects invalid input before downloading',async()=> {
    const {predictCharacter}=await import('./character-recognition');
    await expect(predictCharacter(new Float32Array(783))).rejects.toThrow('Invalid');
    await expect(predictCharacter(new Float32Array(784).fill(NaN))).rejects.toThrow('Invalid');
    expect(fetch).not.toHaveBeenCalled();
  });
  it('surfaces missing output and inference errors',async()=> {
    const {predictCharacter}=await import('./character-recognition');
    runtime.run.mockResolvedValueOnce({});
    await expect(predictCharacter(new Float32Array(784))).rejects.toThrow('did not return');
    runtime.run.mockRejectedValueOnce(new Error('Inference failed'));
    await expect(predictCharacter(new Float32Array(784))).rejects.toThrow('Inference failed');
    await expect(predictCharacter(new Float32Array(784))).resolves.toHaveProperty('character');
  });
});