export const COMPLETION_PAUSE_MS = 900;
export const CHARACTER_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/** Actual opaque drawing pixels -> centered upright EMNIST-compatible white ink. */
export function preprocessDrawing(rgba: ArrayLike<number>, width: number, height: number): Float32Array | null {
  if (rgba.length !== width * height * 4 || width <= 0 || height <= 0) throw new Error("Invalid canvas image.");
  const ink = new Float32Array(width * height);
  let left = width, right = -1, top = height, bottom = -1;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x, k = i * 4;
    const v = (1 - ((rgba[k] ?? 255) * .299 + (rgba[k + 1] ?? 255) * .587 + (rgba[k + 2] ?? 255) * .114) / 255) * ((rgba[k + 3] ?? 255) / 255);
    ink[i] = v;
    if (v > .08) { left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y); }
  }
  if (right < left) return null;
  const cw = right - left + 1, ch = bottom - top + 1;
  const scale = 20 / Math.max(cw, ch);
  const rw = Math.max(1, Math.round(cw * scale)), rh = Math.max(1, Math.round(ch * scale));
  const small = new Float32Array(rw * rh);
  let mass = 0, mx = 0, my = 0;
  for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) {
    const x0=left+x*cw/rw, x1=left+(x+1)*cw/rw;
    const y0=top+y*ch/rh, y1=top+(y+1)*ch/rh;
    let total=0;
    for(let sy=Math.floor(y0);sy<Math.ceil(y1);sy++) for(let sx=Math.floor(x0);sx<Math.ceil(x1);sx++) {
      const overlap=Math.max(0,Math.min(sx+1,x1)-Math.max(sx,x0))*Math.max(0,Math.min(sy+1,y1)-Math.max(sy,y0));
      total+=(ink[sy*width+sx] ?? 0)*overlap;
    }
    const v=total/((x1-x0)*(y1-y0));
    small[y * rw + x] = v; mass += v; mx += v*x; my += v*y;
  }
  if (mass < .01) return null;
  const dx = Math.max(0, Math.min(28-rw, Math.round(13.5-mx/mass)));
  const dy = Math.max(0, Math.min(28-rh, Math.round(13.5-my/mass)));
  const result = new Float32Array(784);
  for (let y=0; y<rh; y++) for (let x=0; x<rw; x++) result[(y+dy)*28+x+dx] = small[y*rw+x] ?? 0;
  return result;
}

export type CharacterGuess = { character: string; class_index: number; confidence: number };
export type CharacterPrediction = CharacterGuess & { top3: CharacterGuess[] };

export function decodeLogits(logits: ArrayLike<number>): CharacterPrediction {
  if (logits.length !== 62) throw new Error("The model must return 62 classes.");
  const values = Array.from(logits);
  if (values.some(v => !Number.isFinite(v))) throw new Error("Invalid model output.");
  const max = Math.max(...values), exp = values.map(v => Math.exp(v-max));
  const sum = exp.reduce((a,b) => a+b,0);
  const top3 = exp.map((v,i) => ({ character: CHARACTER_CLASSES.charAt(i), class_index: i, confidence: v/sum }))
    .sort((a,b) => b.confidence-a.confidence).slice(0,3);
  const first = top3[0];
  if (!first) throw new Error("No model prediction.");
  return { ...first, top3 };
}