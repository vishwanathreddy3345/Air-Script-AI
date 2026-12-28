import { describe, expect, it } from 'vitest';
import { pinchState, visiblePoint } from './hand-geometry';
describe('camera geometry',()=> {
  it('measures pinch in physical pixels and preserves hysteresis',()=> {
    const pts=Array.from({length:21},()=>({x:.5,y:.5}));
    pts[0]={x:.5,y:.75}; // hand length 120 pixels
    pts[4]={x:.5+48/640,y:.5};
    expect(pinchState(pts,640,480,false)).toBe(false);
    expect(pinchState(pts,640,480,true)).toBe(true);
    pts[4]={x:.5+36/640,y:.5};
    expect(pinchState(pts,640,480,false)).toBe(true);
    pts[4]={x:.5+72/640,y:.5};
    expect(pinchState(pts,640,480,true)).toBe(false);
  });
  it('maps wide camera cropping and excludes hidden fingers',()=> {
    expect(visiblePoint({x:.5,y:.5},1280,720)).toEqual({x:320,y:240});
    expect(visiblePoint({x:0,y:.5},1280,720)).toBeNull();
    expect(visiblePoint({x:.125,y:0},1280,720)?.x).toBeCloseTo(640);
    expect(visiblePoint({x:1,y:0},640,480)).toEqual({x:0,y:0});
  });
});