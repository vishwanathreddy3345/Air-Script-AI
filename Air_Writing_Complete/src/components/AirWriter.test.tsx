import { act, fireEvent, render, screen, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AirWriter } from "./AirWriter";

const tracking = vi.hoisted(() => ({ pinching: false, calls: 0, fail: false, missing: false, close: vi.fn(), create: vi.fn() }));
const inference = vi.hoisted(() => ({ predict: vi.fn() }));
vi.mock("@/lib/character-recognition", () => ({ loadCharacterModel: async () => ({}), predictCharacter: inference.predict }));
vi.mock("@mediapipe/tasks-vision", () => ({
  FilesetResolver: { forVisionTasks: async () => ({}) },
  HandLandmarker: { createFromOptions: (...args: unknown[]) => tracking.create(...args) },
}));
function landmarker() { return { close: tracking.close, detectForVideo() {
    if (tracking.fail) throw new Error('Tracking failed');
    tracking.calls++;
    if (tracking.missing) return {landmarks:[]};
    const points = Array.from({length:21}, () => ({x:.5,y:.5}));
    points[0]={x:.5,y:.9}; points[9]={x:.5,y:.5};
    points[4]={x:tracking.pinching ? .52 : .9,y:.5};
    return {landmarks:[points]};
  } }; }

let frame: FrameRequestCallback | undefined;
const pixels = new Uint8ClampedArray(640*480*4).fill(255);
for(let y=100;y<300;y++) for(let x=200;x<220;x++) for(let c=0;c<3;c++) pixels[(y*640+x)*4+c]=0;

beforeEach(() => {
  vi.useFakeTimers(); tracking.pinching=false; tracking.calls=0;
  tracking.fail=false; tracking.missing=false; tracking.close.mockReset(); tracking.create.mockReset().mockImplementation(async()=>landmarker());
  inference.predict.mockReset().mockResolvedValue({character:'1',class_index:1,confidence:.75,top3:[{character:'1',class_index:1,confidence:.75}]});
  vi.stubGlobal('requestAnimationFrame',vi.fn(cb => {frame=cb;return 1;}));
  vi.stubGlobal('cancelAnimationFrame',vi.fn());
  Object.defineProperty(navigator,'mediaDevices',{configurable:true,value:{getUserMedia:async()=>({getTracks:()=>[{stop:vi.fn()}]})}});
  vi.spyOn(HTMLMediaElement.prototype,'play').mockResolvedValue();
  vi.spyOn(HTMLMediaElement.prototype,'readyState','get').mockReturnValue(4);
  let videoTime=0;
  vi.spyOn(HTMLMediaElement.prototype,'currentTime','get').mockImplementation(()=>++videoTime);
  vi.spyOn(HTMLCanvasElement.prototype,'getContext').mockReturnValue({
    fillRect(){},clearRect(){},beginPath(){},moveTo(){},lineTo(){},quadraticCurveTo(){},stroke(){},arc(){},fill(){},getImageData:()=>({data:pixels}),
  } as unknown as CanvasRenderingContext2D);
});
afterEach(() => {cleanup();vi.useRealTimers();vi.restoreAllMocks();vi.unstubAllGlobals();});

async function start() {
  render(<AirWriter />);
  await act(async()=> {fireEvent.click(screen.getByRole('button',{name:'Start Camera'}));});
  expect(screen.getByText('Connected')).toBeTruthy();
}
function tick(pinching:boolean) { tracking.pinching=pinching; act(()=>frame?.(performance.now())); }

describe('Webcam completion integration (simulated landmarks, inference boundary stub)', () => {
  it('closes a landmarker created after unmount', async()=> {
    let resolve: ((value: ReturnType<typeof landmarker>)=>void) | undefined;
    tracking.create.mockImplementation(()=>new Promise(r=>{resolve=r;}));
    const view=render(<AirWriter />);
    await act(async()=>fireEvent.click(screen.getByRole('button',{name:'Start Camera'})));
    view.unmount();
    await act(async()=>resolve?.(landmarker()));
    expect(tracking.close).toHaveBeenCalledTimes(1);
  });
  it('stops a stream that arrives after unmount', async()=> {
    let resolve: ((value: MediaStream)=>void) | undefined;
    const stop=vi.fn();
    navigator.mediaDevices.getUserMedia=vi.fn(()=>new Promise<MediaStream>(r=>{resolve=r;}));
    const view=render(<AirWriter />);
    await act(async()=>fireEvent.click(screen.getByRole('button',{name:'Start Camera'})));
    view.unmount();
    await act(async()=>resolve?.({getTracks:()=>[{stop}]} as unknown as MediaStream));
    expect(stop).toHaveBeenCalledTimes(1);
  });
  it('does not schedule frames after unmount during playback', async()=> {
    let resolve: (()=>void) | undefined;
    vi.mocked(HTMLMediaElement.prototype.play).mockImplementation(()=>new Promise<void>(r=>{resolve=r;}));
    const view=render(<AirWriter />);
    await act(async()=>fireEvent.click(screen.getByRole('button',{name:'Start Camera'})));
    view.unmount();
    await act(async()=>resolve?.());
    expect(requestAnimationFrame).not.toHaveBeenCalled();
  });
  it('reports denied permission', async()=> {
    navigator.mediaDevices.getUserMedia=vi.fn().mockRejectedValue(new DOMException('Denied','NotAllowedError'));
    render(<AirWriter />);
    await act(async()=>fireEvent.click(screen.getByRole('button',{name:'Start Camera'})));
    expect(screen.getByRole('alert').textContent).toContain('permission was denied');
    expect(screen.getByRole('button',{name:'Start Camera'})).not.toBeDisabled();
  });
  it('releases the stream on tracking failure and allows restart', async()=> {
    const stop=vi.fn();
    navigator.mediaDevices.getUserMedia=vi.fn().mockResolvedValue({getTracks:()=>[{stop}]});
    await start();tracking.fail=true;tick(false);
    expect(stop).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('alert').textContent).toBe('Tracking failed');
    tracking.fail=false;
    await act(async()=>fireEvent.click(screen.getByRole('button',{name:'Start Camera'})));
    expect(screen.getByText('Connected')).toBeTruthy();
  });
  it('stops and restarts without recreating the landmarker', async()=> {
    await start();fireEvent.click(screen.getByRole('button',{name:'Stop Camera'}));
    expect(screen.getByText('Disconnected')).toBeTruthy();
    await act(async()=>fireEvent.click(screen.getByRole('button',{name:'Start Camera'})));
    expect(screen.getByText('Connected')).toBeTruthy();
    expect(tracking.create).toHaveBeenCalledTimes(1);
  });
  it('skips duplicate video frames',async()=> {
    vi.spyOn(HTMLMediaElement.prototype,'currentTime','get').mockReturnValue(1);
    await start();tick(false);tick(false);
    expect(tracking.calls).toBe(1);
  });
  it('ends a lost stroke without joining reacquired points',async()=> {
    const ctx=HTMLCanvasElement.prototype.getContext('2d');
    if (!ctx) throw new Error('Missing test canvas');
    const move=vi.spyOn(ctx,'moveTo');
    await start();tick(true);
    tracking.missing=true;tick(true);
    tracking.missing=false;move.mockClear();tick(true);
    expect(move).toHaveBeenCalledTimes(2); // two paths, not a connector
    tick(false);await act(async()=>vi.advanceTimersByTime(900));
    expect(inference.predict).toHaveBeenCalledTimes(1);
  });
  it('waits 900ms after release and includes additional strokes before showing the result',async()=> {
    await start(); tick(true); tick(false);
    await act(async()=>vi.advanceTimersByTime(600));
    expect(inference.predict).not.toHaveBeenCalled();
    tick(true); tick(false);
    await act(async()=>vi.advanceTimersByTime(899));
    expect(inference.predict).not.toHaveBeenCalled();
    await act(async()=>vi.advanceTimersByTime(1));
    expect(inference.predict).toHaveBeenCalledTimes(1);
    expect(inference.predict.mock.calls[0]?.[0]).toHaveLength(784);
    expect(screen.getByText('Confidence: 75.0%')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe('Recognized');
  });
  it('clearing cancels a pending completion',async()=> {
    await start(); tick(true); tick(false);
    fireEvent.click(screen.getByRole('button',{name:'Clear Canvas'}));
    await act(async()=>vi.advanceTimersByTime(1000));
    expect(inference.predict).not.toHaveBeenCalled();
    expect(screen.getByRole('status').textContent).toBe('Waiting for drawing');
  });
  it('shows prediction failures and recovers on the next drawing',async()=> {
    inference.predict.mockRejectedValueOnce(new Error('Model run failed'));
    await start();tick(true);tick(false);
    await act(async()=>vi.advanceTimersByTime(900));
    expect(screen.getByRole('alert').textContent).toBe('Model run failed');
    fireEvent.click(screen.getByRole('button',{name:'Clear Canvas'}));
    tick(true);tick(false);await act(async()=>vi.advanceTimersByTime(900));
    expect(screen.getByRole('status').textContent).toBe('Recognized');
  });
  it('does not run inference for a blank canvas',async()=> {
    const ctx=HTMLCanvasElement.prototype.getContext('2d');
    if (!ctx) throw new Error('Missing test canvas');
    vi.spyOn(ctx,'getImageData').mockReturnValue({data:new Uint8ClampedArray(640*480*4).fill(255)} as ImageData);
    await start();tick(true);tick(false);await act(async()=>vi.advanceTimersByTime(900));
    expect(inference.predict).not.toHaveBeenCalled();
    expect(screen.getByRole('status').textContent).toBe('Waiting for drawing');
  });
  it('discard results returned after clearing',async()=> {
    let resolve: ((value:unknown)=>void) | undefined;
    inference.predict.mockImplementation(()=>new Promise(r=>{resolve=r;}));
    await start(); tick(true); tick(false);
    await act(async()=>vi.advanceTimersByTime(900));
    expect(screen.getByRole('status').textContent).toBe('Recognizing…');
    fireEvent.click(screen.getByRole('button',{name:'Clear Canvas'}));
    await act(async()=>resolve?.({character:'1',class_index:1,confidence:.75,top3:[]}));
    expect(screen.getByRole('status').textContent).toBe('Waiting for drawing');
    expect(screen.queryByText('Recognized Character')).toBeNull();
  });
});