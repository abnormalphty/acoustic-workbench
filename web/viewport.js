import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const Z = new THREE.Vector3(0, 0, 1);
const Y = new THREE.Vector3(0, 1, 0);
const X = new THREE.Vector3(1, 0, 0);
const EDGES = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
const EMPTY = Object.freeze([]);
export const PALETTES = {
  Turbo: ['#30123b','#465cf0','#28bbec','#3ee797','#a2fc3c','#e7d836','#fb8624','#ce3910','#7a0403'],
  Viridis: ['#440154','#472d7b','#3b528b','#2c728e','#21918c','#28ae80','#5ec962','#addc30','#fde725'],
  RdBu: ['#b2182b','#d6604d','#f4a582','#fddbc7','#f7f7f7','#d1e5f0','#92c5de','#4393c3','#2166ac'],
  Twilight: ['#e2d9e2','#9ab5c5','#6289a6','#644b88','#39134b','#672950','#ad6171','#cf9b8b','#e2d9e2'],
};
export const DEFAULT_DISPLAY = {
  x: false, y: true, z: true, tubeAxis: false, tubeCross: false,
  xPosition: .5, yPosition: .5, zPosition: .5, tubeCrossPosition: .5,
  surface: false, iso: false, threshold: null, opacity: .38, vector: false,
  quantity: 'spl', palette: 'Turbo', minimum: null, maximum: null,
  speed: .65, phase: 0, playing: false, clip: false, clipAxis: 'x', clipPosition: .5,
};
export const UNITS = {pa:'|p| · Pa', spl:'SPL · dB', real:'Re(p) · Pa', phase:'相位 · °'};
const quantities = {pa:0, spl:1, real:2, phase:3};

export function fieldValue(re, im, quantity, phase = 0) {
  if (quantity === 'phase') return Math.atan2(im, re) * 180 / Math.PI;
  if (quantity === 'real') return re * Math.cos(phase) - im * Math.sin(phase);
  const magnitude = Math.hypot(re, im);
  return quantity === 'spl' ? 20 * Math.log10(Math.max(1e-16, magnitude / 2e-5)) : magnitude;
}
const vector3 = (point) => new THREE.Vector3(...point);
const mix = (first, second, amount) => first + (second - first) * amount;

function free(group) {
  for (const element of [...group.children]) {
    element.traverse(child => {
      child.geometry?.dispose();
      if (Array.isArray(child.material)) child.material.forEach(mat => mat.dispose());
      else child.material?.dispose();
    });
    group.remove(element);
  }
}
function lines(positions, color, opacity = 1, clippingPlane = null) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({
    color, transparent: opacity < 1, opacity,
    clippingPlanes: clippingPlane ? [clippingPlane] : null,
  }));
}
function wireTriangles(points, triangles) {
  const positions = [];
  for (const triangle of triangles) {
    for (let vertex = 0; vertex < 3; vertex++) {
      positions.push(...points[triangle[vertex]], ...points[triangle[(vertex + 1) % 3]]);
    }
  }
  return positions;
}
function bodyMaterial(color, opacity = 1) {
  return new THREE.MeshStandardMaterial({
    color, transparent: opacity < 1, opacity, side: THREE.DoubleSide,
    depthWrite: opacity === 1, roughness: .52, metalness: .1,
  });
}
function cylinder(radius, length, center, axis, color, options = {}) {
  const geometry = new THREE.CylinderGeometry(radius, radius, length, 48, 1, !!options.open);
  const mesh = new THREE.Mesh(geometry, bodyMaterial(color, options.opacity));
  mesh.position.copy(center);
  mesh.quaternion.setFromUnitVectors(Y, axis);
  return mesh;
}
function disc(outer, inner, center, axis, color) {
  const geometry = inner ? new THREE.RingGeometry(inner, outer, 48) : new THREE.CircleGeometry(outer, 48);
  const mesh = new THREE.Mesh(geometry, bodyMaterial(color));
  mesh.position.copy(center);
  mesh.quaternion.setFromUnitVectors(Z, axis);
  return mesh;
}
function roomOutline(size, color, opacity) {
  const box = new THREE.BoxGeometry(...size);
  box.translate(...size.map(value => value / 2));
  const edges = new THREE.EdgesGeometry(box);
  box.dispose();
  return new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color, transparent:true, opacity }));
}
function floorGrid(size) {
  const vertices = [];
  const longestSide = Math.max(...size);
  const step = Math.max(longestSide/24,longestSide > 5 ? .5 : .1);
  for (let x = 0; x <= size[0] + 1e-9; x += step) vertices.push(x, 0, -.001, x, size[1], -.001);
  for (let y = 0; y <= size[1] + 1e-9; y += step) vertices.push(0, y, -.001, size[0], y, -.001);
  return lines(vertices, 0x6685a2, .22);
}
function roomFloor(size) {
  const geometry = new THREE.PlaneGeometry(size[0],size[1]);
  geometry.translate(size[0]/2,size[1]/2,-.002);
  return new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({
    color:0x688aad, side:THREE.DoubleSide, transparent:true, opacity:.10, depthWrite:false,
  }));
}
function rangeOf(pressure, quantity) {
  if (quantity === 'phase') return [-180, 180];
  const values = pressure.flatMap(value => value ? [fieldValue(value[0], value[1], quantity)] : []);
  if (!values.length) return quantity === 'spl' ? [0, 80] : [0, 1];
  if (quantity === 'real') {
    const bound = Math.max(...rangeOf(pressure,'pa'), 1e-15);
    return [-bound,bound];
  }
  values.sort((a,b) => a-b);
  const top = values[Math.round(.995 * (values.length - 1))];
  const bottom = quantity === 'pa' ? 0 : Math.max(top-65, Math.floor(values[Math.floor(.035*(values.length-1))]/5)*5);
  if (quantity === 'spl') {
    const upper = Math.ceil(top/5)*5;
    return [Math.min(bottom, upper-5), upper];
  }
  return [bottom, Math.max(top, bottom + 1e-15)];
}
function materialPalette(name) {
  const entries = PALETTES[name] ?? PALETTES.Turbo;
  const bytes = new Uint8Array(entries.length * 4);
  entries.forEach((hex, index) => {
    const rgb = Number.parseInt(hex.slice(1),16);
    const offset = index*4;
    bytes.set([(rgb>>16)&255, (rgb>>8)&255, rgb&255,255],offset);
  });
  const texture = new THREE.DataTexture(bytes,entries.length,1);
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}
function fieldMaterial(texture, doubleSided = true, fixedAlpha = 1) {
  return new THREE.ShaderMaterial({
    uniforms: {
      palette: {value:texture}, limits: {value:new THREE.Vector2(0,1)}, phase: {value:0},
      quantity: {value:0}, opacity: {value:fixedAlpha}, useConstant: {value:false}, constantValue: {value:0},
    },
    vertexShader: `
      attribute vec2 pressure;
      varying vec2 p;
      void main() {
        p = pressure;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec2 p;
      uniform vec2 limits;
      uniform int quantity;
      uniform float phase, opacity, constantValue;
      uniform bool useConstant;
      uniform sampler2D palette;
      void main() {
        float value = length(p);
        if (quantity == 1) value = 20.0 * log(max(1.e-16, value / 0.00002)) / log(10.0);
        if (quantity == 2) value = p.x * cos(phase) - p.y * sin(phase);
        if (quantity == 3) value = (p.x == 0.0 && p.y == 0.0) ? 0.0 : degrees(atan(p.y, p.x));
        if (useConstant) value = constantValue;
        float fraction = clamp((value-limits.x)/(limits.y-limits.x), 0.0, 1.0);
        gl_FragColor = vec4(texture2D(palette, vec2(fraction,0.5)).rgb, opacity);
      }`,
    side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
    transparent: fixedAlpha < 1, depthWrite: fixedAlpha === 1,
  });
}
function makeFieldMesh(positions, complexes, material) {
  const shape = new THREE.BufferGeometry();
  shape.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  shape.setAttribute('pressure', new THREE.Float32BufferAttribute(complexes, 2));
  return new THREE.Mesh(shape, material);
}
function polygonOrder(intersections) {
  if (intersections.length !== 4) return intersections;
  const [origin, one, two] = intersections.map(point => vector3(point.xyz));
  const side = one.sub(origin).normalize();
  const normal = side.clone().cross(two.sub(origin)).normalize();
  const perpendicular = normal.cross(side).normalize();
  const center = new THREE.Vector3();
  intersections.forEach(point => center.add(vector3(point.xyz)));
  center.multiplyScalar(.25);
  return intersections.map(point => {
    const radial = vector3(point.xyz).sub(center);
    return [Math.atan2(radial.dot(perpendicular),radial.dot(side)), point];
  }).sort((a,b) => a[0]-b[0]).map(pair => pair[1]);
}
function tetraIntersections(mesh, scalars, cutoff, pressure = null, edgesOnly = false) {
  const positions = [], complexes = [];
  for (const tet of mesh.tets) {
    const a0 = scalars[tet[0]], a1 = scalars[tet[1]], a2 = scalars[tet[2]], a3 = scalars[tet[3]];
    if (a0 == null || a1 == null || a2 == null || a3 == null) continue;
    if (Math.min(a0,a1,a2,a3) >= cutoff || Math.max(a0,a1,a2,a3) < cutoff) continue;
    const candidates = [];
    for (const [left, right] of EDGES) {
      const i = tet[left], j = tet[right], a = scalars[i], b = scalars[j];
      if ((a < cutoff) === (b < cutoff)) continue;
      const proportion = (cutoff-a)/(b-a), pi = mesh.points[i], pj = mesh.points[j];
      const xyz = [mix(pi[0],pj[0],proportion),mix(pi[1],pj[1],proportion),mix(pi[2],pj[2],proportion)];
      if (candidates.some(point => (
        Math.abs(point.xyz[0]-xyz[0]) < 1e-10 && Math.abs(point.xyz[1]-xyz[1]) < 1e-10 && Math.abs(point.xyz[2]-xyz[2]) < 1e-10
      ))) continue;
      const ci = pressure?.[i], cj = pressure?.[j];
      const complex = ci && cj ? [mix(ci[0],cj[0],proportion),mix(ci[1],cj[1],proportion)] : [0,0];
      candidates.push({xyz,complex});
    }
    if (candidates.length < 3) continue;
    const polygon = polygonOrder(candidates);
    if (edgesOnly) {
      for (let k = 0; k < polygon.length; k++) positions.push(...polygon[k].xyz,...polygon[(k+1)%polygon.length].xyz);
    } else {
      for (let k = 1; k < polygon.length-1; k++) {
        for (const point of [polygon[0],polygon[k],polygon[k+1]]) {
          positions.push(...point.xyz);
          complexes.push(...point.complex);
        }
      }
    }
  }
  return {positions, complexes};
}
function surfaceTriangles(mesh, pressure, tags) {
  const positions = [], complexes = [];
  for (const tag of tags) {
    for (const triangle of mesh.boundaries[tag] ?? EMPTY) {
      if (triangle.some(index => !pressure[index])) continue;
      for (const index of triangle) {
        positions.push(...mesh.points[index]);
        complexes.push(...pressure[index]);
      }
    }
  }
  return {positions, complexes};
}
function boreSurface(mesh, tube) {
  const bore = [];
  if (!tube?.enabled) return bore;
  const start = vector3(tube.start), axis = vector3(tube.axis);
  const innerShellEdge = (tube.radius + .45*tube.thickness)**2;
  const temp = new THREE.Vector3();
  for (const triangle of mesh.boundaries.tube_wall ?? EMPTY) {
    const withinBore = triangle.every(index=> {
      temp.fromArray(mesh.points[index]).sub(start);
      const station = temp.dot(axis);
      return temp.lengthSq()-station**2 < innerShellEdge;
    });
    if (withinBore) bore.push(triangle);
  }
  return bore;
}
function projectedNodes(points, normal) {
  return points.map(p => p[0]*normal.x + p[1]*normal.y + p[2]*normal.z);
}

export class Viewport {
  constructor(root, axisRoot, onPhase) {
    this.root = root;
    this.axisRoot = axisRoot;
    this.onPhase = onPhase;
    this.renderer = new THREE.WebGLRenderer({antialias:true, alpha:true, preserveDrawingBuffer:true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    this.renderer.localClippingEnabled = true;
    this.renderer.setClearColor(0x000000,0);
    root.append(this.renderer.domElement);
    this.badge = document.createElement('canvas');
    this.badge.width = 132;
    this.badge.height = 124;
    axisRoot.append(this.badge);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, .001, 1000);
    this.camera.up.copy(Z);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = .11;
    this.dirty = true;
    this.controls.addEventListener('change',()=>this.dirty=true);
    this.controls.minDistance = .02;
    this.controls.maxDistance = 1000;
    this.geometryGroup = new THREE.Group();
    this.room = new THREE.Group();
    this.meshGroup = new THREE.Group();
    this.boundaryLines = new THREE.Group();
    this.clipLines = new THREE.Group();
    this.sliceGroup = new THREE.Group();
    this.sliceCache = new Map();
    this.projectionCache = new Map();
    this.surfaceGroup = new THREE.Group();
    this.isoGroup = new THREE.Group();
    this.vectorGroup = new THREE.Group();
    this.meshGroup.add(this.boundaryLines,this.clipLines);
    this.scene.add(this.room,this.geometryGroup,this.meshGroup,this.sliceGroup,this.surfaceGroup,this.isoGroup,this.vectorGroup);
    this.scene.add(new THREE.HemisphereLight(0xf0f7ff,0x527191,2.0));
    const key = new THREE.DirectionalLight(0xf4f7ff,2.5);
    key.position.set(1.5,-2,3);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x8acfff,1.6);
    rim.position.set(-2,1,1);
    this.scene.add(rim);
    this.display = {...DEFAULT_DISPLAY};
    this.mode = 'geometry';
    this.palette = materialPalette(this.display.palette);
    this.clipPlane = new THREE.Plane();
    this.setCamera('iso');
    this.setMode('geometry');
    this.resize = new ResizeObserver(() => this.onResize());
    this.resize.observe(root);
    this.lastFrame = 0;
    this.lastPhaseReport = 0;
    this.render = this.render.bind(this);
    requestAnimationFrame(this.render);
  }
  onResize() {
    const {width, height} = this.root.getBoundingClientRect();
    if (!width || !height) return;
    this.renderer.setSize(width,height,false);
    this.camera.aspect = width/height;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }
  setCamera(id) {
    const size = this.geometry?.room.size ?? [1.6,1.2,1.1];
    const center = vector3(size).multiplyScalar(.5);
    const maximum = Math.max(...size);
    const offsets = {iso:[1.30,-1.60,1.12],xy:[0,0,2.4],xz:[0,-2.25,0],yz:[2.25,0,0]};
    this.camera.up.copy(id === 'xy' ? Y : Z);
    this.camera.position.copy(center).addScaledVector(vector3(offsets[id] ?? offsets.iso),maximum);
    this.camera.near = Math.max(.0001, maximum/5000);
    this.camera.far = maximum*60;
    this.controls.maxDistance = maximum*45;
    this.camera.lookAt(center);
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(center);
    this.controls.update();
    this.dirty = true;
  }
  setGeometry(geometry) {
    if (this.geometry === geometry) return;
    const fit = !this.geometry || Math.max(...geometry.room.size)/Math.max(...this.geometry.room.size) > 1.6 ||
      Math.max(...geometry.room.size)/Math.max(...this.geometry.room.size) < .6;
    this.geometry = geometry;
    free(this.room);
    free(this.geometryGroup);
    const size = geometry.room.size;
    this.room.add(roomOutline(size, 0x9ebbd5,.64),floorGrid(size),roomFloor(size));
    if (geometry.tube?.enabled !== false && geometry.tube?.start && geometry.tube?.end) this.drawTube(geometry.tube);
    if (geometry.speaker?.center) this.drawSpeaker(geometry.speaker);
    if (geometry.mic?.position) this.drawMic(geometry.mic);
    for (const reference of geometry.references ?? EMPTY) {
      const marker = new THREE.Mesh(new THREE.OctahedronGeometry(Math.max(...size)*.012),bodyMaterial(0xc5aeff));
      marker.position.copy(vector3(reference));
      this.geometryGroup.add(marker);
    }
    if (fit) this.setCamera('iso');
    this.dirty = true;
  }
  drawTube(tube) {
    const axis = vector3(tube.axis).normalize();
    const start = vector3(tube.start);
    const end = vector3(tube.end);
    const center = start.clone().lerp(end,.5);
    const length = Number(tube.length) || start.distanceTo(end);
    const outer = tube.radius+tube.thickness;
    this.geometryGroup.add(
      cylinder(outer,length,center,axis,0x47a6d3,{open:true}),
      cylinder(tube.radius,length,center,axis,0x2f6d9b,{open:true}),
    );
    for (const [position, face, sign] of [[start,tube.start_bc,-1],[end,tube.end_bc,1]]) {
      const open = (typeof face === 'string' ? face : face?.kind) === 'open';
      if (open) this.geometryGroup.add(disc(outer,tube.radius,position,axis,0x7cddff));
      else this.geometryGroup.add(cylinder(outer,tube.thickness,position.clone().addScaledVector(axis,sign*tube.thickness/2),axis,0x3a82b5));
    }
    const line = lines([...start.toArray(),...end.toArray()],0x78cdf1,.6);
    this.geometryGroup.add(line);
  }
  drawSpeaker(speaker) {
    const face = vector3(speaker.center);
    const axis = vector3(speaker.axis).normalize();
    const center = face.clone().addScaledVector(axis,-speaker.depth/2);
    if (speaker.body === 'box') {
      const box = new THREE.Mesh(new THREE.BoxGeometry(speaker.width,speaker.height,speaker.depth),bodyMaterial(0x586b7c));
      box.position.copy(center);
      if (speaker.right && speaker.up) {
        box.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(vector3(speaker.right),vector3(speaker.up),axis));
      } else box.quaternion.setFromUnitVectors(Z,axis);
      this.geometryGroup.add(box);
    } else {
      this.geometryGroup.add(cylinder(speaker.radius,speaker.depth,center,axis,0x5d7183));
    }
    const visibleFace = face.clone().addScaledVector(axis,.00012);
    this.geometryGroup.add(disc(speaker.radius,0,visibleFace,axis,0xffa348));
    const inner = visibleFace.clone().addScaledVector(axis,.00007);
    this.geometryGroup.add(disc(speaker.radius*.64,speaker.radius*.60,inner,axis,0xffdfaa));
  }
  drawMic(mic) {
    const face = vector3(mic.position);
    const axis = vector3(mic.axis).normalize();
    if (mic.model === 'solid') {
      const center = face.clone().addScaledVector(axis,-mic.length/2);
      this.geometryGroup.add(cylinder(mic.radius,mic.length,center,axis,0x65b49f));
    }
    if (mic.model === 'point') {
      const marker = new THREE.Mesh(new THREE.SphereGeometry(Math.max(...this.geometry.room.size)*.009,16,12),bodyMaterial(0x8bf1bb));
      marker.position.copy(face);
      this.geometryGroup.add(marker);
    } else this.geometryGroup.add(disc(mic.radius,0,face.clone().addScaledVector(axis,.0001),axis,0x85e8bd));
  }
  setMode(mode) {
    this.mode = mode;
    this.geometryGroup.visible = mode === 'geometry';
    this.meshGroup.visible = mode === 'mesh';
    for (const group of [this.sliceGroup,this.surfaceGroup,this.isoGroup,this.vectorGroup]) group.visible = mode === 'field';
    this.dirty = true;
  }
  setMesh(mesh) {
    if (this.mesh === mesh) return;
    this.mesh = mesh;
    this.projectionCache.clear();
    this.clearSlices();
    free(this.boundaryLines);
    const groups = Object.entries(mesh.boundaries ?? {});
    for (const [tag, facets] of groups) {
      const walls = ['left','right','front','back','bottom','top'].includes(tag);
      const color = walls ? 0x93bade : tag.startsWith('speaker') ? 0xffb052 : tag.startsWith('mic') ? 0x8be1ba : 0x69cff7;
      this.boundaryLines.add(lines(wireTriangles(mesh.points,facets),color,walls ? .27 : .77,this.clipPlane));
    }
    this.updateMeshClip();
    this.rebuildField();
    this.dirty = true;
  }
  updateMeshClip() {
    free(this.clipLines);
    this.clipPlane.setComponents(0,0,0,1);
    if (!this.mesh || !this.display.clip) return;
    const direction = {x:X,y:Y,z:Z}[this.display.clipAxis];
    const axis = {x:0,y:1,z:2}[this.display.clipAxis];
    const cutoff = this.geometry.room.size[axis]*this.display.clipPosition;
    this.clipPlane.normal.copy(direction).negate();
    this.clipPlane.constant = cutoff;
    const scalar = this.planeNodes(direction);
    const intersect = tetraIntersections(this.mesh,scalar,cutoff,null,true);
    this.clipLines.add(lines(intersect.positions,0xf6ca7d,.86));
  }
  setField(field) {
    if (this.field === field) return;
    this.field = field;
    this.clearSlices();
    this.fieldRanges = {};
    this.rebuildField();
    this.dirty = true;
  }
  setDisplay(display) {
    const previous = this.display;
    this.display = {...display};
    if (previous.palette !== display.palette) {
      this.palette.dispose();
      this.palette = materialPalette(display.palette);
    }
    if (['clip','clipAxis','clipPosition'].some(name => previous[name] !== display[name])) this.updateMeshClip();
    const sliceKeys = ['x','y','z','tubeAxis','tubeCross','xPosition','yPosition','zPosition','tubeCrossPosition'];
    if (sliceKeys.some(name => previous[name] !== display[name])) this.rebuildSlices();
    if (previous.surface !== display.surface) this.rebuildSurfaces();
    const isoKeys = ['iso','threshold','quantity','opacity','minimum','maximum','phase'];
    if (isoKeys.some(name => previous[name] !== display[name])) this.rebuildIso();
    if (previous.vector !== display.vector) this.rebuildVectors();
    this.updateMaterials();
    this.dirty = true;
  }
  rebuildField() {
    this.rebuildSlices();
    this.rebuildSurfaces();
    this.rebuildIso();
    this.rebuildVectors();
    this.updateMaterials();
  }
  clearSlices() {
    free(this.sliceGroup);
    this.sliceCache.clear();
  }
  planeNodes(normal) {
    const key = normal.toArray().join(',');
    if (!this.projectionCache.has(key)) {
      this.projectionCache.set(key,projectedNodes(this.mesh.points,normal));
    }
    return this.projectionCache.get(key);
  }
  rebuildSlices() {
    if (!this.mesh || !this.field || !this.geometry) return;
    const {display} = this;
    const dimensions = this.geometry.room.size;
    const planes = new Map();
    if (display.x) planes.set('x',[X,dimensions[0]*display.xPosition]);
    if (display.y) planes.set('y',[Y,dimensions[1]*display.yPosition]);
    if (display.z) planes.set('z',[Z,dimensions[2]*display.zPosition]);
    const tube = this.geometry.tube;
    if (tube?.enabled !== false && tube?.start && tube?.axis) {
      const start = vector3(tube.start), axis = vector3(tube.axis).normalize();
      if (display.tubeAxis) {
        const normal = axis.clone().cross(Math.abs(axis.dot(Z)) > .96 ? Y : Z).normalize();
        planes.set('longitudinal',[normal,start.dot(normal)]);
      }
      if (display.tubeCross) {
        const position = start.clone().addScaledVector(axis,tube.length*display.tubeCrossPosition);
        planes.set('cross',[axis,position.dot(axis)]);
      }
    }
    for (const [name, cached] of this.sliceCache) {
      const next = planes.get(name);
      if (next && next[0].equals(cached.normal) && next[1] === cached.cutoff) continue;
      this.sliceGroup.remove(cached.model);
      cached.model.geometry.dispose();
      cached.model.material.dispose();
      this.sliceCache.delete(name);
    }
    for (const [name,[normal,cutoff]] of planes) {
      if (this.sliceCache.has(name)) continue;
      const points = this.planeNodes(normal);
      const cut = tetraIntersections(this.mesh,points,cutoff,this.field.pressure);
      const model = makeFieldMesh(cut.positions,cut.complexes,fieldMaterial(this.palette));
      this.sliceCache.set(name,{normal,cutoff,model});
      this.sliceGroup.add(model);
    }
  }
  rebuildSurfaces() {
    free(this.surfaceGroup);
    if (!this.display.surface || !this.mesh || !this.field) return;
    const room = ['left','right','front','back','bottom','top'];
    const tube = ['bore','tube_start','tube_end'];
    const others = ['speaker','mic'];
    const walls = surfaceTriangles(this.mesh,this.field.pressure,room);
    const wallMaterial = fieldMaterial(this.palette,true,.31);
    const wallMesh = makeFieldMesh(walls.positions,walls.complexes,wallMaterial);
    wallMesh.renderOrder = 2;
    this.surfaceGroup.add(wallMesh);
    const interior = {
      ...this.mesh,
      boundaries:{...this.mesh.boundaries,bore:boreSurface(this.mesh,this.geometry.tube)},
    };
    const solids = surfaceTriangles(interior,this.field.pressure,[...tube,...others]);
    this.surfaceGroup.add(makeFieldMesh(solids.positions,solids.complexes,fieldMaterial(this.palette)));
  }
  rebuildIso() {
    free(this.isoGroup);
    if (!this.display.iso || !this.mesh || !this.field) return;
    const quantity = this.display.quantity;
    const threshold = this.getThreshold();
    const scalars = this.field.pressure.map(value => value ? fieldValue(value[0],value[1],quantity,this.display.phase) : null);
    const cut = tetraIntersections(this.mesh,scalars,threshold,this.field.pressure);
    const material = fieldMaterial(this.palette,true,this.display.opacity);
    material.uniforms.useConstant.value = true;
    material.uniforms.constantValue.value = threshold;
    this.isoGroup.add(makeFieldMesh(cut.positions,cut.complexes,material));
  }
  getRange() {
    const quantity = this.display.quantity;
    this.fieldRanges ??= {};
    this.fieldRanges[quantity] ??= rangeOf(this.field?.pressure ?? EMPTY,quantity);
    const limits = this.fieldRanges[quantity];
    const first = this.display.minimum ?? limits[0];
    const last = this.display.maximum ?? limits[1];
    return last > first ? [first,last] : limits;
  }
  getThreshold() {
    if (Number.isFinite(this.display.threshold)) return this.display.threshold;
    const [low,high] = this.getRange();
    return mix(low,high,.60);
  }
  rebuildVectors() {
    free(this.vectorGroup);
    this.velocityArrows = [];
    const velocity = this.field?.velocity;
    if (!this.display.vector || !velocity?.points?.length) return;
    const values = velocity.values ?? EMPTY;
    let peak = 0;
    for (const value of values) {
      if (value?.every(Boolean)) peak = Math.max(peak, Math.hypot(...value.flat()));
    }
    this.vectorScale = (this.geometry?.tube?.radius ?? .05)*1.35/Math.max(peak,1e-22);
    for (let i = 0; i < velocity.points.length; i++) {
      if (!values[i]?.every(component => Array.isArray(component) && component.every(Number.isFinite))) continue;
      const arrow = new THREE.ArrowHelper(X,vector3(velocity.points[i]),.01,0xe6faff,.004,.002);
      this.velocityArrows.push({arrow, velocity:values[i]});
      this.vectorGroup.add(arrow);
    }
    this.updateVectors();
  }
  updateVectors() {
    for (const {arrow,velocity} of this.velocityArrows ?? EMPTY) {
      const p = this.display.phase;
      const direction = vector3(velocity.map(([re,im]) => re*Math.cos(p)-im*Math.sin(p)));
      const length = direction.length()*this.vectorScale;
      arrow.visible = length > .0001;
      if (!arrow.visible) continue;
      arrow.setDirection(direction.normalize());
      arrow.setLength(length,length*.32,length*.19);
    }
  }
  updateMaterials() {
    const range = this.getRange();
    for (const group of [this.sliceGroup,this.surfaceGroup,this.isoGroup]) {
      for (const model of group.children) {
        const uniforms = model.material.uniforms;
        uniforms.palette.value = this.palette;
        uniforms.limits.value.set(...range);
        uniforms.quantity.value = quantities[this.display.quantity];
        uniforms.phase.value = this.display.phase;
      }
    }
    this.updateVectors();
  }
  drawBadge() {
    const context = this.badge.getContext('2d');
    if (!context) return;
    const {width,height} = this.badge;
    context.clearRect(0,0,width,height);
    const origin = [width*.53,height*.56];
    const inverse = this.camera.quaternion.clone().invert();
    context.font = '600 18px system-ui';
    context.lineWidth = 3.5;
    for (const [axis, label, color] of [[X,'X','#ff838a'],[Y,'Y','#80dfac'],[Z,'Z','#8cbeff']]) {
      const vector = axis.clone().applyQuaternion(inverse);
      const location = [origin[0]+vector.x*37,origin[1]-vector.y*37];
      context.strokeStyle = color;
      context.fillStyle = color;
      context.beginPath();
      context.moveTo(...origin);
      context.lineTo(...location);
      context.stroke();
      context.fillText(label,location[0]+(vector.x < 0 ? -15 : 4),location[1]+(vector.y < 0 ? 13 : -2));
    }
    context.fillStyle = '#e3edf9';
    context.beginPath();
    context.arc(...origin,4.5,0,2*Math.PI);
    context.fill();
  }
  render(now) {
    requestAnimationFrame(this.render);
    if (!this.root.clientWidth || !this.root.clientHeight) {
      this.lastFrame = now;
      return;
    }
    if (this.display.playing && this.mode === 'field' && this.field) {
      this.dirty = true;
      const step = Math.min(.1,(now-this.lastFrame)*.001);
      this.display.phase = (this.display.phase+2*Math.PI*this.display.speed*step)%(2*Math.PI);
      for (const group of [this.sliceGroup,this.surfaceGroup]) {
        for (const model of group.children) model.material.uniforms.phase.value = this.display.phase;
      }
      this.updateVectors();
      const heavyIso = this.display.iso && this.mesh.tets.length > 200000;
      if (now-this.lastPhaseReport > (heavyIso ? 265 : 95)) {
        if (this.display.iso && this.display.quantity === 'real') {
          this.rebuildIso();
          this.updateMaterials();
        }
        this.lastPhaseReport = now;
        this.onPhase?.(this.display.phase);
      }
    }
    this.lastFrame = now;
    this.controls.update();
    if (!this.dirty) return;
    this.renderer.render(this.scene,this.camera);
    this.drawBadge();
    this.dirty = false;
  }
  screenshot() {
    if (!this.root.clientWidth || !this.root.clientHeight) return null;
    const canvas = document.createElement('canvas');
    canvas.width = this.renderer.domElement.width;
    canvas.height = this.renderer.domElement.height;
    const context = canvas.getContext('2d');
    context.fillStyle = '#14263b';
    context.fillRect(0,0,canvas.width,canvas.height);
    context.drawImage(this.renderer.domElement,0,0);
    context.drawImage(this.badge,16,canvas.height-113,109,102);
    if (this.mode === 'field' && this.field) {
      const length = Math.min(canvas.height*.6,340);
      const x = canvas.width-115, y=68;
      const gradient = context.createLinearGradient(x,y+length,x,y);
      const colors = PALETTES[this.display.palette] ?? PALETTES.Turbo;
      colors.forEach((color,i)=>gradient.addColorStop(i/(colors.length-1),color));
      context.fillStyle=gradient;
      context.fillRect(x,y,15,length);
      context.fillStyle='#e8f0fa';
      context.font='13px system-ui';
      context.fillText(UNITS[this.display.quantity],x,y-14);
      const [low,high] = this.getRange();
      [high,(low+high)/2,low].forEach((value,i)=>
        context.fillText(value.toPrecision(3),x+22,y+8+i*(length-8)/2));
      context.fillText(`${this.field.frequency} Hz`,x,y+length+24);
    }
    return canvas.toDataURL('image/png');
  }
}
