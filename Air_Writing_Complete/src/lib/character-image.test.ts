import { describe, expect, it } from "vitest";
import { CHARACTER_CLASSES, COMPLETION_PAUSE_MS, decodeLogits, preprocessDrawing } from "./character-image";

function image(width: number, height: number, rectangle?: number[]) {
  const pixels = new Uint8ClampedArray(width*height*4).fill(255);
  if (rectangle) {
    const [left=0,top=0,right=0,bottom=0] = rectangle;
    for(let y=top;y<bottom;y++) for(let x=left;x<right;x++) for(let c=0;c<3;c++) pixels[(y*width+x)*4+c]=0;
  }
  return pixels;
}

describe("Actual character image contract", () => {
  it("keeps all 62 classes in official Phase 3 order", () => {
    expect(CHARACTER_CLASSES).toBe("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");
    for(let i=0;i<62;i++) {
      const logits = new Float32Array(62); logits[i]=10;
      const prediction = decodeLogits(logits);
      expect(prediction.class_index).toBe(i);
      expect(prediction.character).toBe(CHARACTER_CLASSES.charAt(i));
      expect(prediction.top3).toHaveLength(3);
      expect(prediction.confidence).toBeGreaterThan(.99);
    }
  });
  it("does not predict a blank drawing", () => expect(preprocessDrawing(image(80,60),80,60)).toBeNull());
  it("crops excessive margins and preserves tall proportions", () => {
    const pixels = preprocessDrawing(image(100,100,[60,10,70,50]),100,100);
    expect(pixels).not.toBeNull();
    const active = Array.from(pixels ?? []).map((v,i) => ({v,x:i%28,y:Math.floor(i/28)})).filter(p => p.v>.5);
    expect(Math.max(...active.map(p=>p.x))-Math.min(...active.map(p=>p.x))+1).toBe(5);
    expect(Math.max(...active.map(p=>p.y))-Math.min(...active.map(p=>p.y))+1).toBe(20);
    expect(active.reduce((s,p)=>s+p.x,0)/active.length).toBeCloseTo(14,0);
    expect(active.reduce((s,p)=>s+p.y,0)/active.length).toBeCloseTo(13.5,0);
    expect(pixels?.length).toBe(784);
    expect(Math.max(...(pixels ?? []))).toBe(1);
  });
  it("uses a short configurable pause, not webcam-frame prediction", () => expect(COMPLETION_PAUSE_MS).toBe(900));
  it("rejects incorrect model output", () => expect(()=>decodeLogits(new Float32Array(61))).toThrow());
  it('preserves a thin detached mark inside a large bounding box',()=> {
    const rgba=image(640,480,[100,50,110,450]);
    for(let y=50;y<450;y++) for(let x=499;x<509;x++) for(let c=0;c<3;c++) rgba[(y*640+x)*4+c]=0;
    for(let y=200;y<205;y++) for(let x=300;x<305;x++) for(let c=0;c<3;c++) rgba[(y*640+x)*4+c]=0;
    const pixels=preprocessDrawing(rgba,640,480);
    if (!pixels) throw new Error('Missing drawing');
    const center=Array.from(pixels).filter((v,i)=>i%28>=12 && i%28<=16 && v>0);
    expect(center.length).toBeGreaterThan(0);
  });
});