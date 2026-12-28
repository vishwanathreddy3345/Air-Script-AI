import modelAsset from "@/assets/character-cnn.asset.json";
import { decodeLogits, type CharacterPrediction } from "./character-image";
import type { InferenceSession } from "onnxruntime-web";

let sessionPromise: Promise<InferenceSession> | undefined;

export async function loadCharacterModel() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import("onnxruntime-web/wasm");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      const response = await fetch(import.meta.env['VITE_CHARACTER_MODEL_URL'] || modelAsset.url);
      if (!response.ok) throw new Error("The trained character model could not be downloaded.");
      const bytes = await response.arrayBuffer();
      const digest = await crypto.subtle.digest("SHA-256", bytes);
      const hash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2,"0")).join("");
      if (hash !== "383f7773e5badf7d12ac644124e4a40af80695de639e95b00fbcfb245fddb7da") throw new Error("Trained model integrity check failed.");
      return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    })().catch(error => { sessionPromise = undefined; throw error; });
  }
  return sessionPromise;
}

export async function predictCharacter(pixels: Float32Array): Promise<CharacterPrediction> {
  if (pixels.length !== 784 || pixels.some(v => !Number.isFinite(v) || v < 0 || v > 1)) throw new Error("Invalid character image.");
  const session = await loadCharacterModel();
  const ort = await import("onnxruntime-web/wasm");
  const output = await session.run({ image: new ort.Tensor("float32", pixels, [1,1,28,28]) });
  const logits = output['logits'];
  if (!logits) throw new Error("The trained model did not return a prediction.");
  return decodeLogits(logits.data as Float32Array);
}