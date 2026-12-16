'use client';

import {useEffect,useRef,useState} from 'react';
import * as THREE from 'three';
import {pointMaterial,referenceGrid} from '../lib/scene-materials';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

export type ScenePoint = {id:number; xyz:number[]; group?:number; color?:number[]; strength?:number; size?:number; pickable?:boolean};
export type SceneConnection = {source:number; target:number; weight:number};
export type SceneBounds={min:number[];max:number[]};
export type SceneAnnotation={group:number;xyz:number[];label:string};
type Props={axisLabels?:[string,string,string];fixedBounds?:SceneBounds;annotations?:SceneAnnotation[];labelGroups?:number[];onConnectionPick?:(source:number,target:number)=>void; selectedConnection?:{source:number;target:number}; connections?:SceneConnection[]; points:ScenePoint[]; selected?:number; selectedGroup?:number; activity?:number[]; focusGroup?:number|null; resetKey?:number; onPick?:(id:number,group?:number)=>void; onProject?:(x:number,y:number)=>void; large?:boolean; label:string};

export default function Scene({axisLabels,fixedBounds,annotations,labelGroups,points,connections,selectedConnection,onConnectionPick,selected,selectedGroup,activity,focusGroup,resetKey,onPick,onProject,large,label}:Props){
 const host=useRef<HTMLDivElement>(null);const latest=useRef({labelGroups,selected,selectedGroup,activity,connections,selectedConnection,onConnectionPick,onPick,onProject});latest.current={labelGroups,selected,selectedGroup,activity,connections,selectedConnection,onConnectionPick,onPick,onProject};
 const savedView=useRef<{position:THREE.Vector3;target:THREE.Vector3}|null>(null);
 const engine=useRef<any>(null);const marker=useRef<HTMLDivElement>(null);const [error,setError]=useState(false);
 useEffect(()=>{
  if(!host.current||!points.length)return;
  const element=host.current;let renderer:THREE.WebGLRenderer;
  try{renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance'});}catch{setError(true);return;}
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setClearColor(0x12232b,0);element.insertBefore(renderer.domElement,element.firstChild);
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(40,1,.01,100);
  const bounds=fixedBounds?new THREE.Box3(new THREE.Vector3(...fixedBounds.min as [number,number,number]),new THREE.Vector3(...fixedBounds.max as [number,number,number])):new THREE.Box3().setFromPoints(points.map(p=>new THREE.Vector3(...p.xyz as [number,number,number])));
  const center=bounds.getCenter(new THREE.Vector3()),span=bounds.getSize(new THREE.Vector3());const scale=2.25/Math.max(span.x,span.y,span.z,1e-5);
  const vectors=points.map(p=>new THREE.Vector3(...p.xyz as [number,number,number]).sub(center).multiplyScalar(scale));
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(vectors.flatMap(v=>v.toArray()),3));
  const rgb=points.flatMap(p=>p.color??[.20,.78,.70]);geometry.setAttribute('color',new THREE.Float32BufferAttribute(rgb,3));
  geometry.setAttribute('pointSize',new THREE.Float32BufferAttribute(points.map(point=>point.size??1),1));
  const intensities=new Float32Array(points.length).fill(.75);geometry.setAttribute('strength',new THREE.BufferAttribute(intensities,1));
  const material=pointMaterial(renderer.getPixelRatio(),!!large,points.length<=100);
  // Draw the highlighted observations last so faint context cannot obscure them.
  const order=points.map((_,index)=>index);
  order.sort((a,b)=>(points[a].strength??1)-(points[b].strength??1));
  geometry.setIndex(order);
  const cloud=new THREE.Points(geometry,material);scene.add(cloud);

  const groupCenters = new Map<number, THREE.Vector3>();
  const groupCounts = new Map<number, number>();
  points.forEach((point, index) => {
    if (point.group === undefined || point.id < 0) return;
    const centroid = groupCenters.get(point.group) ?? new THREE.Vector3();
    centroid.add(vectors[index]);
    groupCenters.set(point.group, centroid);
    groupCounts.set(point.group, (groupCounts.get(point.group) ?? 0) + 1);
  });
  for (const [group, centroid] of groupCenters) centroid.divideScalar(groupCounts.get(group)!);
  const linkGeometry = new THREE.BufferGeometry();
  const linkMaterial = new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: .7, depthWrite: false
  });
  const linkLines = new THREE.LineSegments(linkGeometry, linkMaterial);
  linkLines.frustumCulled = false;
  scene.add(linkLines);
  let previousConnections: SceneConnection[] | undefined;
  let previousConnectionGroup: number | undefined;
  let previousSelectedConnection: typeof selectedConnection;

  const labelRoot=document.createElement('div');labelRoot.className='pca-label-layer';element.appendChild(labelRoot);
  const labels=(annotations??[]).map(annotation=>{
   const node=document.createElement('div');node.className='pca-label';node.dataset.group=String(annotation.group);
   const number=document.createElement('span');number.textContent='G'+String(annotation.group).padStart(2,'0');
   const description=document.createElement('strong');description.textContent=annotation.label;node.appendChild(number);node.appendChild(description);labelRoot.appendChild(node);
   return {node,group:annotation.group,position:new THREE.Vector3(...annotation.xyz as [number,number,number]).sub(center).multiplyScalar(scale)};
  });
  let hoveredGroup:number|undefined;
  const hover=document.createElement('div');
  hover.className='point-hover';
  hover.hidden=true;
  element.appendChild(hover);
  const clearHover=()=>{
   hoveredGroup=undefined;
   hover.hidden=true;
  };
  const grid=referenceGrid();
  scene.add(grid);
  const axes=Array.from(element.querySelectorAll<HTMLElement>('.axis'));
  const directions=[new THREE.Vector3(1,0,0),new THREE.Vector3(0,1,0),new THREE.Vector3(0,0,1)];
  const direction=new THREE.Vector3();
  let redraw=true,frameStarted=false;
  function orientAxes(){
   const placed: {x:number;y:number}[]=[];
   axes.forEach((axis,index)=>{
    direction.copy(directions[index]).transformDirection(camera.matrixWorldInverse);
    const x=direction.x, y=-direction.y;
    const labelX=x*36;
    let labelY=y*36;
    // Separate the labels when two projected axes align edge-on.
    for(const other of placed){
     if(Math.abs(labelX-other.x)<36 && Math.abs(labelY-other.y)<14){
      labelY=other.y+(other.y>0?-14:14);
     }
    }
    placed.push({x:labelX,y:labelY});
    axis.style.transform=`translate(${labelX}px,${labelY}px) translate(-50%,-50%)`;
    axis.style.opacity=String(.78+.22*direction.z);
    axis.style.zIndex=String(Math.round(10+direction.z*5));
    axis.parentElement!.style.setProperty('--line-'+index,`rotate(${Math.atan2(y,x)}rad) scaleX(${Math.hypot(x,y)})`);
   });
  }
  const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.085;controls.minDistance=.25;controls.maxDistance=15;controls.enablePan=true;
  controls.addEventListener('change',()=>{redraw=true});
  if(savedView.current){camera.position.copy(savedView.current.position);controls.target.copy(savedView.current.target)}else{camera.position.set(2.6,1.75,3.4);if(fixedBounds)camera.position.normalize().multiplyScalar(1.2/Math.tan(camera.fov*Math.PI/360)*1.25);controls.target.set(0,0,0)}controls.update();
  const resize=()=>{const w=element.clientWidth,h=element.clientHeight;redraw=true;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();};
  const observer=new ResizeObserver(resize);observer.observe(element);resize();

  const connectionAt = (clientX: number, clientY: number) => {
    const rect = renderer.domElement.getBoundingClientRect();
    let found: SceneConnection | null = null;
    let distance = 36;
    for (const connection of latest.current.connections ?? []) {
      const a = groupCenters.get(connection.source)?.clone().project(camera);
      const b = groupCenters.get(connection.target)?.clone().project(camera);
      if (!a || !b || a.z < -1 || a.z > 1 || b.z < -1 || b.z > 1) continue;
      const ax = (a.x * .5 + .5) * rect.width + rect.left;
      const ay = (-a.y * .5 + .5) * rect.height + rect.top;
      const bx = (b.x * .5 + .5) * rect.width + rect.left;
      const by = (-b.y * .5 + .5) * rect.height + rect.top;
      const dx = bx - ax, dy = by - ay;
      const length = dx * dx + dy * dy;
      if (length < 1) continue;
      const t = ((clientX - ax) * dx + (clientY - ay) * dy) / length;
      if (t < .04 || t > .96) continue;
      const candidate = (clientX - ax - t * dx) ** 2 + (clientY - ay - t * dy) ** 2;
      if (candidate < distance) {distance = candidate; found = connection;}
    }
    return {connection: found, distance};
  };
  const projected=new THREE.Vector3();
  function pickTarget(event:PointerEvent){
   const rect=renderer.domElement.getBoundingClientRect();
   const mouseX=event.clientX-rect.left, mouseY=event.clientY-rect.top;
   let distance=150;
   let target:{point:ScenePoint;x:number;y:number}|undefined;
   for(let i=0;i<vectors.length;i++){
    if(points[i].pickable===false)continue;
    projected.copy(vectors[i]).project(camera);
    if(projected.z < -1 || projected.z > 1)continue;
    const x=(projected.x*.5+.5)*rect.width;
    const y=(-projected.y*.5+.5)*rect.height;
    const squared=(x-mouseX)**2+(y-mouseY)**2;
    if(squared<distance){
     distance=squared;
     target={point:points[i],x,y};
    }
   }
   if(latest.current.onConnectionPick && distance>4){
    const hit=connectionAt(event.clientX,event.clientY);
    if(hit.connection && hit.distance<distance)return {connection:hit.connection};
   }
   return {target};
  }
  function preview(event:PointerEvent){
   if(event.buttons || event.pointerType==='touch')return;
   const {target,connection}=pickTarget(event);
   hoveredGroup=target?.point.group;
   hover.hidden=!target;
   if(target)hover.style.transform=`translate(${target.x}px,${target.y}px)`;
   renderer.domElement.style.cursor=target||connection?'pointer':'grab';
   renderer.domElement.title=connection
    ? 'Groups '+connection.source+' and '+connection.target+' - view shared images'
    : annotations?.find(annotation=>annotation.group===hoveredGroup)?.label??'';
  }
  let down=[0,0];
  function onDown(event:PointerEvent){
   clearHover();
   down=[event.clientX,event.clientY];
  }
  function choose(event:PointerEvent){
   if(Math.hypot(event.clientX-down[0],event.clientY-down[1])>5)return;
   const {target,connection}=pickTarget(event);
   if(connection)latest.current.onConnectionPick?.(connection.source,connection.target);
   else if(target)latest.current.onPick?.(target.point.id,target.point.group);
  }
  const events=new AbortController();
  const options={signal:events.signal};
  renderer.domElement.addEventListener('pointerdown',onDown,options);
  renderer.domElement.addEventListener('pointerup',choose,options);
  renderer.domElement.addEventListener('pointermove',preview,options);
  renderer.domElement.addEventListener('pointerleave',clearHover,options);
  renderer.domElement.addEventListener('wheel',clearHover,{...options,passive:true});
  let frame=0,lastGroup:number|undefined,lastActivity:undefined|number[];let tween:any=null;
  const idMap=new Map(points.map((p,i)=>[p.id,i]));
  const render=()=>{
   frame=requestAnimationFrame(render);const now=performance.now();
   if(tween){redraw=true;const t=Math.min(1,(now-tween.start)/600),s=t*t*(3-2*t);camera.position.lerpVectors(tween.from,tween.to,s);controls.target.lerpVectors(tween.targetFrom,tween.targetTo,s);if(t===1)tween=null;}
   controls.update();
   const state=latest.current;
   if(!frameStarted||state.activity!==lastActivity||state.selectedGroup!==lastGroup){
    frameStarted=true;redraw=true;
    for(let i=0;i<points.length;i++){const group=points[i].group;const value=group!==undefined&&state.activity?Math.max(.04,Math.min(1,state.activity[group])):.80;intensities[i]=value*(points[i].strength??1);}
    geometry.attributes.strength.needsUpdate=true;lastActivity=state.activity;lastGroup=state.selectedGroup;
   }

   if (state.connections !== previousConnections || state.selectedGroup !== previousConnectionGroup || state.selectedConnection !== previousSelectedConnection) {
     redraw=true;
     const positions: number[] = [];
     const colors: number[] = [];
     for (const connection of state.connections ?? []) {
       const from = groupCenters.get(connection.source);
       const to = groupCenters.get(connection.target);
       if (!from || !to) continue;
       positions.push(...from.toArray(), ...to.toArray());
       const selected = connection.source === state.selectedGroup || connection.target === state.selectedGroup;
       const chosen = state.selectedConnection?.source === connection.source &&
         state.selectedConnection?.target === connection.target;
       const color = new THREE.Color(chosen ? '#ffe6a0' : selected ? '#75efc3' : '#72aab9');
       color.multiplyScalar(.3 + .7 * connection.weight);
       colors.push(...color.toArray(), ...color.toArray());
     }
     linkGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
     linkGeometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
     linkGeometry.setDrawRange(0, positions.length / 3);
     linkLines.visible = positions.length > 0;
     element.dataset.renderedConnections = String(positions.length / 6);
     previousConnections = state.connections;
     previousConnectionGroup = state.selectedGroup;
     previousSelectedConnection = state.selectedConnection;
   }

   if(redraw){
    renderer.render(scene,camera);
    orientAxes();
    redraw=false;
   }
   const fullLabelGroup=hoveredGroup??state.selectedGroup??state.labelGroups?.[0];
   for(const annotation of labels){
    const show=annotation.group===fullLabelGroup;
    if(!show){annotation.node.style.display='none';continue;}
    const position=annotation.position.clone().project(camera);
    annotation.node.style.display=position.z>-1&&position.z<1?'':'none';
    annotation.node.style.transform=`translate(${(position.x*.5+.5)*element.clientWidth}px,${(-position.y*.5+.5)*element.clientHeight}px)`;
    annotation.node.className='pca-label expanded'+(annotation.group===state.selectedGroup?' chosen':'');
   }
   const which=state.selected===undefined?undefined:idMap.get(state.selected);
   if(which!==undefined&&marker.current){const v=vectors[which].clone().project(camera),rect=element.getBoundingClientRect();const x=(v.x*.5+.5)*rect.width,y=(-v.y*.5+.5)*rect.height;marker.current.style.transform=`translate(${x}px,${y}px)`;marker.current.style.opacity=v.z>-1&&v.z<1?'1':'0';state.onProject?.(x+rect.left,y+rect.top);}
   else if(marker.current)marker.current.style.opacity='0';
  };render();
  engine.current={camera,controls,vectors,points,focus:(group:number|null)=>{
   let target=new THREE.Vector3(),radius=1.2;
   if(group!==null){const vs=vectors.filter((_,i)=>points[i].group===group);if(vs.length){const box=new THREE.Box3().setFromPoints(vs);box.getCenter(target);radius=Math.max(.24,box.getSize(new THREE.Vector3()).length()*.5);}}
   const direction=camera.position.clone().sub(controls.target).normalize();const position=target.clone().addScaledVector(direction,radius/Math.tan(camera.fov*Math.PI/360)*1.25);
   tween={start:performance.now(),from:camera.position.clone(),to:position,targetFrom:controls.target.clone(),targetTo:target};
  }};
  return()=>{events.abort();hover.remove();labelRoot.remove();savedView.current={position:camera.position.clone(),target:controls.target.clone()};cancelAnimationFrame(frame);observer.disconnect();controls.dispose();linkGeometry.dispose();linkMaterial.dispose();geometry.dispose();material.dispose();grid.geometry.dispose();grid.material.dispose();renderer.dispose();renderer.domElement.remove();engine.current=null;};
 },[points,large,fixedBounds,annotations]);
 useEffect(()=>{if(focusGroup!==undefined)engine.current?.focus(focusGroup);},[focusGroup,resetKey]);
 return <div className={'scene '+(large?'scene-large':'')} ref={host} data-pca-bounds={fixedBounds?JSON.stringify(fixedBounds):undefined} data-selected-connection={selectedConnection ? selectedConnection.source+'-'+selectedConnection.target : undefined} role="img" aria-label={label}>
  <div className="scene-vignette"/><div className="selected-point" ref={marker}><span/></div>
  <div className="axis-compass">
   <i/><i/><i/>
   {(axisLabels??['PC 1','PC 2','PC 3']).map((name,index)=><span key={index} className="axis">{name}</span>)}
  </div>
  {error&&<div className="scene-error">This browser could not start WebGL. Try a browser with hardware acceleration enabled.</div>}
 </div>;
}

