type Point = { x: number; y: number };
export function pinchState(points: Point[], width: number, height: number, previous: boolean): boolean {
  const distance = (a: number, b: number) => {
    const p = points[a], q = points[b];
    return p && q ? Math.hypot((p.x-q.x)*width, (p.y-q.y)*height) : 0;
  };
  return distance(4,8)/Math.max(distance(0,9),1e-6) < (previous ? .5 : .35);
}

/** Coordinates of the mirrored, centered object-cover region. */
export function visiblePoint(point: Point, width: number, height: number, targetWidth=640, targetHeight=480): Point | null {
  const scale=Math.max(targetWidth/width,targetHeight/height);
  const x=((1-point.x)*width*scale-(width*scale-targetWidth)/2);
  const y=point.y*height*scale-(height*scale-targetHeight)/2;
  return x<0 || x>targetWidth || y<0 || y>targetHeight ? null : {x,y};
}