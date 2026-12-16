import * as THREE from 'three';

// Shade a sphere inside each point sprite. The outer part of the sprite
// carries the glow, so even dense clouds only need one draw call.
export function pointMaterial(pixelRatio:number, large:boolean, sparse:boolean) {
 return new THREE.ShaderMaterial({
  transparent:true,
  depthWrite:false,
  vertexColors:true,
  uniforms:{
   pixelRatio:{value:pixelRatio},
   baseSize:{value:large ? 3.8 : 2.8},
   minimumSize:{value:sparse ? 5 : 1.6},
  },
  vertexShader:`
   attribute float pointSize;
   attribute float strength;
   uniform float pixelRatio, baseSize, minimumSize;
   varying vec3 tint;
   varying float opacity, lightLevel, radius;
   void main() {
    vec4 view = modelViewMatrix * vec4(position, 1.);
    gl_Position = projectionMatrix * view;
    float depth = max(.01, -view.z);
    float diameter = clamp(baseSize * pointSize * 4.1 / depth, minimumSize, 22.);
    radius = diameter * pixelRatio * .5;
    gl_PointSize = radius * 5.;
    tint = color;
    opacity = clamp(strength * 1.22, 0., 1.);
    lightLevel = mix(.66, 1.14, smoothstep(-1.15, 1.15, (modelViewMatrix * vec4(position, 0.)).z));
   }`,
  fragmentShader:`
   varying vec3 tint;
   varying float opacity, lightLevel, radius;
   void main() {
    vec2 xy = (gl_PointCoord - .5) * vec2(5., -5.);
    float r = length(xy);
    float edge = .55 / radius;
    float core = 1. - smoothstep(1. - edge, 1. + edge, r);
    float halo = exp(-1.8 * max(r - .85, 0.)) * (1. - smoothstep(1.7, 2.5, r));
    if (core + halo < .003) discard;
    vec3 normal = normalize(vec3(xy, sqrt(max(0., 1. - dot(xy, xy)))));
    vec3 light = normalize(vec3(-.48, .7, .72));
    vec3 halfVector = normalize(light + vec3(0., 0., 1.));
    float diffuse = max(0., dot(normal, light));
    float specular = pow(max(0., dot(normal, halfVector)), 26.);
    float rim = pow(1. - normal.z, 2.);
    vec3 surface = tint * (.54 + .68 * diffuse)
                 + vec3(.94, .98, 1.) * (.8 * specular + .29 * rim);
    vec3 color = mix(tint, surface, smoothstep(1., 3., radius));
    float glow = halo * opacity * .46;
    gl_FragColor = vec4(mix(tint, color, core) * lightLevel, opacity * mix(glow, 1., core));
   }`,
 });
}

// The grid fades at the edges and at grazing angles as cells fall below a pixel.
export function referenceGrid() {
 const material = new THREE.ShaderMaterial({
  transparent:true,
  depthWrite:false,
  side:THREE.DoubleSide,
  vertexShader:`
   varying vec2 plane;
   void main(){
    plane = position.xy;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
   }`,
  fragmentShader:`
   varying vec2 plane;
   float grid(vec2 cells) {
    vec2 width = max(fwidth(cells), vec2(.0001));
    vec2 distanceToLine = abs(fract(cells + .5) - .5) / width;
    vec2 line = (1. - smoothstep(vec2(.0), vec2(1.), distanceToLine))
              * (1. - smoothstep(vec2(.15), vec2(.55), width));
    return max(line.x, line.y);
   }
   void main() {
    float fade = 1. - smoothstep(.65, 2.8, length(plane));
    float lines = .12 * grid(plane * 5.) + .22 * grid(plane);
    gl_FragColor = vec4(.33, .73, .82, (.06 + lines) * fade);
   }`,
 });
 const grid = new THREE.Mesh(new THREE.PlaneGeometry(5.6,5.6),material);
 grid.rotation.x = -Math.PI/2;
 grid.position.y = -1.22;
 grid.renderOrder = -1;
 return grid;
}
