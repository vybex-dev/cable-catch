import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { GTAOPass } from "three/addons/postprocessing/GTAOPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { makeBoosterMaps, makeCableMaps, makeDeckMaps, makeSoftSpriteTexture, makeWaterNormalMap } from "./textures.js";

// Physics is Z-up (x forward, y left, z up). Three.js is Y-up (X right, Y up, Z toward viewer).
// Right-handed mapping: (px, py, pz) -> (px, pz, -py) and quat (w, x, y, z) -> (x, z, -y, w).
function toThreeVec(p, out = new THREE.Vector3()) {
  return out.set(p[0], p[2], -p[1]);
}

function toThreeQuat(q, out = new THREE.Quaternion()) {
  return out.set(q[1], q[3], -q[2], q[0]).normalize();
}

const OUTWARD = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

const SEA_PARAMS = {
  calm: { amp: 0.06, chop: 0.25, foam: 0.04 },
  moderate: { amp: 0.42, chop: 0.55, foam: 0.24 },
  rough: { amp: 0.95, chop: 0.85, foam: 0.55 },
  extreme: { amp: 1.65, chop: 1.0, foam: 0.88 },
};

const CAMERA_PRESETS = {
  follow: { pos: [30, 56, 34], target: [0, 46, 0] },
  overview: { pos: [58, 62, 66], target: [0, 38, 0] },
  close: { pos: [19, 55, 22], target: [0, 45, 0] },
  side: { pos: [0, 50, 96], target: [0, 44, 0] },
  top: { pos: [0, 128, 0.01], target: [0, 45, 0] },
  deck: { pos: [-22, 5.5, 19], target: [0, 46, 0] },
  onboard: { pos: [3.4, 65, 0], target: [0, 45, 0] },
  orbit: { pos: [54, 62, 54], target: [0, 46, 0] },
};

export class RealisticScene {
  constructor(canvas, geometry) {
    this.canvas = canvas;
    this.g = geometry;
    this.splitMode = false;
    this.camMode = "follow";
    this.followTarget = new THREE.Vector3(0, geometry.plane_height + 10, 0);
    this.prevFollowTarget = this.followTarget.clone();
    this.latestDesiredTarget = this.followTarget.clone();
    this._tmpBase = new THREE.Vector3();
    this._tmpDelta = new THREE.Vector3();
    this._tmpOnboardPos = new THREE.Vector3();
    this._tmpOnboardLook = new THREE.Vector3();
    this._raycaster = new THREE.Raycaster();
    this._plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -geometry.plane_height);
    this._hitPt = new THREE.Vector3();
    this.elapsedTime = 0;

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0xaac3da, 0.0007);

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.5, 6000);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 200;
    this.controls.minDistance = 10;
    this.controls.maxPolarAngle = Math.PI * 0.495;

    this._setupSkyAndLighting();
    this._buildOcean();
    this._initSharedAssets();

    this.rigs = [this._createRig(true), this._createRig(false)];
    this.rigs[1].root.visible = false;

    this._setupPostProcessing();
    this.setCameraPreset("follow");
    this.resize();
  }

  _setupSkyAndLighting() {
    this.sunDir = new THREE.Vector3().setFromSphericalCoords(
      1, THREE.MathUtils.degToRad(62), THREE.MathUtils.degToRad(48));
    const makeDome = (radius) => new THREE.Mesh(
      new THREE.SphereGeometry(radius, 48, 24),
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        depthWrite: false,
        uniforms: {
          uTop: { value: new THREE.Color(0x1d4f8f) },
          uMid: { value: new THREE.Color(0x6fa3d0) },
          uHorizon: { value: new THREE.Color(0xbdd3e6) },
          uSun: { value: this.sunDir },
        },
        vertexShader: `varying vec3 vDir;
          void main() {
            vDir = position;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }`,
        fragmentShader: `uniform vec3 uTop, uMid, uHorizon, uSun; varying vec3 vDir;
          void main() {
            vec3 d = normalize(vDir);
            float h = max(d.y, 0.0);
            vec3 c = mix(uHorizon, uMid, smoothstep(0.0, 0.16, h));
            c = mix(c, uTop, smoothstep(0.12, 0.7, h));
            c += vec3(1.0, 0.75, 0.45) * pow(max(dot(d, uSun), 0.0), 600.0) * 2.0;
            gl_FragColor = vec4(c, 1.0);
          }`,
      }));
    const sky = makeDome(1000);
    sky.userData.noAO = true;
    sky.renderOrder = -1;
    this.scene.add(sky);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const envScene = new THREE.Scene();
    envScene.add(makeDome(50));
    this.scene.environment = pmrem.fromScene(envScene, 0.02).texture;
    this.scene.environmentIntensity = 0.6;
    pmrem.dispose();

    const hemi = new THREE.HemisphereLight(0xcbe8ff, 0x1c3c52, 0.55);
    this.scene.add(hemi);

    this.sunLight = new THREE.DirectionalLight(0xffead0, 2.6);
    this.sunLight.position.copy(this.sunDir).multiplyScalar(140);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.radius = 2.6;
    this.sunLight.shadow.camera.near = 25;
    this.sunLight.shadow.camera.far = 260;
    const d = 52;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d + 22;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0004;
    this.sunLight.shadow.normalBias = 0.035;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);
    this.sunLight.target.position.set(0, 22, 0);
  }

  _buildVolumetricRays() {
    // Volumetric sun shafts slanted along -sunDir + soft Fresnel edge fade
    this.volumetricGroup = new THREE.Group();
    this.volumetricGroup.userData.noAO = true;
    const rayMat = new THREE.ShaderMaterial({
      uniforms: {
        uColor: { value: new THREE.Color(0xfff1d2) },
        uIntensity: { value: 0.085 },
      },
      vertexShader: `
        varying vec2 vUv;
        varying vec3 vNormalW;
        varying vec3 vViewDir;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vNormalW = normalize(mat3(modelMatrix) * normal);
          vViewDir = normalize(cameraPosition - wp.xyz);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uIntensity;
        varying vec2 vUv;
        varying vec3 vNormalW;
        varying vec3 vViewDir;
        void main() {
          float edge = pow(abs(dot(vNormalW, vViewDir)), 1.7);
          float vertical = smoothstep(0.0, 0.35, vUv.y) * smoothstep(1.0, 0.25, vUv.y);
          float alpha = edge * vertical * uIntensity;
          gl_FragColor = vec4(uColor, alpha);
        }
      `,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const shaftGeo = new THREE.CylinderGeometry(7, 20, 140, 20, 1, true);
    const down = new THREE.Vector3(0, -1, 0);
    const sunDown = this.sunDir.clone().negate().normalize();
    const qRay = new THREE.Quaternion().setFromUnitVectors(down, sunDown);

    for (const [ox, oy, oz, sx] of [
      [-18, 62, -14, 1.0],
      [14, 68, 10, 0.85],
      [4, 58, -26, 1.15],
    ]) {
      const shaft = new THREE.Mesh(shaftGeo, rayMat);
      shaft.position.set(ox, oy, oz);
      shaft.quaternion.copy(qRay);
      shaft.scale.set(sx, 1, sx);
      shaft.userData.noAO = true;
      this.volumetricGroup.add(shaft);
    }
    this.scene.add(this.volumetricGroup);
  }

  _setupPostProcessing() {
    const w = Math.max(1, this.canvas.clientWidth || 800);
    const h = Math.max(1, this.canvas.clientHeight || 600);
    this.composer = new EffectComposer(this.renderer);
    this.renderPass = new RenderPass(this.scene, this.camera);
    this.composer.addPass(this.renderPass);

    this.gtaoPass = new GTAOPass(this.scene, this.camera, w, h);
    this.gtaoPass.output = GTAOPass.OUTPUT.Default;
    this.gtaoPass.blendIntensity = 0.72;
    this.gtaoPass.updateGtaoMaterial({
      radius: 1.9,
      distanceExponent: 1.4,
      scale: 1.1,
      samples: 12,
    });
    // Exclude sky, flames, crash flash, and volumetric beams from AO depth/normal buffer
    const origOverride = this.gtaoPass.overrideVisibility.bind(this.gtaoPass);
    this.gtaoPass.overrideVisibility = () => {
      origOverride();
      this.scene.traverse((obj) => {
        if (obj.userData && obj.userData.noAO) obj.visible = false;
      });
    };
    this.composer.addPass(this.gtaoPass);

    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.22, 0.4, 1.6);
    this.composer.addPass(this.bloomPass);

    this.outputPass = new OutputPass();
    this.composer.addPass(this.outputPass);
  }

  _buildOcean() {
    this.oceanUniforms = {
      uTime: { value: 0 },
      uWaveAmp: { value: SEA_PARAMS.calm.amp },
      uChop: { value: SEA_PARAMS.calm.chop },
      uFoam: { value: SEA_PARAMS.calm.foam },
    };

    const geo = new THREE.PlaneGeometry(1400, 1400, 160, 160);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), z = pos.getZ(i);
      const f = 1 + 5 * (Math.max(Math.abs(x), Math.abs(z)) / 700) ** 4;
      pos.setXYZ(i, x * f, pos.getY(i), z * f);
    }
    geo.computeBoundingSphere();

    this.waterNormal = makeWaterNormalMap();
    const mat = new THREE.MeshStandardMaterial({
      color: 0x08324a,
      normalMap: this.waterNormal,
      normalScale: new THREE.Vector2(0.3, 0.3),
      roughness: 0.3,
      metalness: 0.1,
      envMapIntensity: 0.9,
    });

    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uTime = this.oceanUniforms.uTime;
      shader.uniforms.uWaveAmp = this.oceanUniforms.uWaveAmp;
      shader.uniforms.uChop = this.oceanUniforms.uChop;
      shader.uniforms.uFoam = this.oceanUniforms.uFoam;

      shader.vertexShader = shader.vertexShader
        .replace(
          "#include <common>",
          `#include <common>
          uniform float uTime;
          uniform float uWaveAmp;
          uniform float uChop;
          varying float vWaveCrest;
          varying vec3 vWorldPos;
          float waveHeight(vec2 p, out vec2 grad) {
            float h = 0.0;
            grad = vec2(0.0);
            vec2 dirs[4];
            dirs[0] = normalize(vec2(0.85, 0.52));
            dirs[1] = normalize(vec2(-0.55, 0.83));
            dirs[2] = normalize(vec2(0.32, -0.94));
            dirs[3] = normalize(vec2(-0.91, -0.41));
            float freqs[4]; freqs[0]=0.075; freqs[1]=0.13; freqs[2]=0.24; freqs[3]=0.42;
            float speeds[4]; speeds[0]=1.05; speeds[1]=1.4; speeds[2]=1.85; speeds[3]=2.4;
            float amps[4]; amps[0]=0.52; amps[1]=0.28; amps[2]=0.13; amps[3]=0.07;
            for (int i = 0; i < 4; i++) {
              float ph = dot(p, dirs[i]) * freqs[i] + uTime * speeds[i];
              float a = amps[i] * uWaveAmp;
              float s = sin(ph);
              float c = cos(ph);
              h += a * s;
              grad += dirs[i] * (a * freqs[i] * c * (1.0 + uChop * 0.6));
            }
            return h;
          }`
        )
        .replace(
          "#include <beginnormal_vertex>",
          `#include <beginnormal_vertex>
          vec2 wGrad;
          float wH = waveHeight(position.xz, wGrad);
          objectNormal = normalize(vec3(-wGrad.x, 1.0, -wGrad.y));`
        )
        .replace(
          "#include <begin_vertex>",
          `#include <begin_vertex>
          transformed.y += wH;
          vWaveCrest = clamp((wH / max(uWaveAmp, 0.05)) * 0.5 + 0.5, 0.0, 1.0);
          vWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          "#include <common>",
          `#include <common>
          uniform float uFoam;
          varying float vWaveCrest;
          varying vec3 vWorldPos;`
        )
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
          float distFade = 1.0 - smoothstep(140.0, 620.0, length(vWorldPos.xz));
          float crestFoam = smoothstep(0.76 - uFoam * 0.25, 0.98, vWaveCrest) * uFoam * 0.72 * distFade;
          float hullDist = length(vec2(vWorldPos.x * 0.45, vWorldPos.z * 0.9));
          float wake = smoothstep(19.0, 14.0, hullDist) * smoothstep(11.0, 14.5, hullDist) * 0.35;
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.84, 0.91, 0.95), clamp(crestFoam + wake, 0.0, 0.85));`
        );
    };

    const ocean = new THREE.Mesh(geo, mat);
    ocean.position.y = -2.2;
    ocean.receiveShadow = true;
    this.scene.add(ocean);
  }

  _initSharedAssets() {
    const deckMaps = makeDeckMaps();
    const boosterMaps = makeBoosterMaps();
    const cableMaps = makeCableMaps();
    this.assets = {
      deckMaps,
      boosterMaps,
      cableMaps,
      spriteTex: makeSoftSpriteTexture(),
      hullMat: new THREE.MeshStandardMaterial({ color: 0x334b60, roughness: 0.54, metalness: 0.36 }),
      stripeMat: new THREE.MeshStandardMaterial({ color: 0xa83b24, roughness: 0.65, metalness: 0.15 }),
      coamMat: new THREE.MeshStandardMaterial({ color: 0xd98a26, roughness: 0.52, metalness: 0.28 }),
      superMat: new THREE.MeshStandardMaterial({ color: 0xd8dfe6, roughness: 0.48, metalness: 0.22 }),
      glassMat: new THREE.MeshStandardMaterial({ color: 0x102838, roughness: 0.08, metalness: 0.88, envMapIntensity: 1.65 }),
      darkMetal: new THREE.MeshStandardMaterial({ color: 0x364450, roughness: 0.48, metalness: 0.55 }),
      contMat: new THREE.MeshStandardMaterial({ color: 0xc45a28, roughness: 0.62, metalness: 0.28 }),
      steelMat: new THREE.MeshStandardMaterial({ color: 0x6c7c89, roughness: 0.38, metalness: 0.78 }),
      beamMat: new THREE.MeshStandardMaterial({ color: 0x4b5a66, roughness: 0.36, metalness: 0.82 }),
      beaconMat: new THREE.MeshBasicMaterial({ color: new THREE.Color(2.6, 0.55, 0.2), toneMapped: false }),
      carriageMat: new THREE.MeshStandardMaterial({ color: 0xe07b28, roughness: 0.42, metalness: 0.48 }),
      winchMat: new THREE.MeshStandardMaterial({ color: 0x26323c, roughness: 0.35, metalness: 0.84 }),
      finMat: new THREE.MeshStandardMaterial({ color: 0x4b5862, roughness: 0.34, metalness: 0.82 }),
      legMat: new THREE.MeshStandardMaterial({ color: 0x1b2126, roughness: 0.62, metalness: 0.35 }),
      bellMat: new THREE.MeshStandardMaterial({ color: 0x2b3036, roughness: 0.28, metalness: 0.90, side: THREE.DoubleSide }),
      capMat: new THREE.MeshStandardMaterial({ color: 0x222c34, roughness: 0.42, metalness: 0.48 }),
    };
    this.assets.deckMat = new THREE.MeshStandardMaterial({
      map: deckMaps.map,
      normalMap: deckMaps.normalMap,
      normalScale: new THREE.Vector2(1.1, 1.1),
      roughnessMap: deckMaps.roughnessMap,
      roughness: 1.0,
      metalness: 0.22,
    });
    this.assets.boosterMat = new THREE.MeshStandardMaterial({
      map: boosterMaps.map,
      normalMap: boosterMaps.normalMap,
      normalScale: new THREE.Vector2(0.85, 0.85),
      roughnessMap: boosterMaps.roughnessMap,
      roughness: 1.0,
      metalness: 0.38,
      envMapIntensity: 1.05,
    });
  }

  _createRig(withDynamicLight) {
    const root = new THREE.Group();
    this.scene.add(root);
    const deckGroup = new THREE.Group();
    const boosterGroup = new THREE.Group();
    root.add(deckGroup, boosterGroup);

    const M = this.g.travel_max;
    const planeH = this.g.plane_height;
    const a = this.assets;

    // Hull & Deck
    const hullShape = new THREE.Shape();
    hullShape.moveTo(-36, -15.5);
    hullShape.lineTo(24, -15.5);
    hullShape.quadraticCurveTo(39, -12.5, 45, 0);
    hullShape.quadraticCurveTo(39, 12.5, 24, 15.5);
    hullShape.lineTo(-36, 15.5);
    hullShape.closePath();

    const hullGeo = new THREE.ExtrudeGeometry(hullShape, {
      depth: 5.5, bevelEnabled: true, bevelThickness: 0.7, bevelSize: 0.7, bevelSegments: 2,
    });
    hullGeo.rotateX(Math.PI / 2);
    const hull = new THREE.Mesh(hullGeo, a.hullMat);
    hull.position.y = -0.35;
    hull.castShadow = true;
    hull.receiveShadow = true;
    deckGroup.add(hull);

    const stripeGeo = new THREE.ExtrudeGeometry(hullShape, { depth: 1.3, bevelEnabled: false });
    stripeGeo.rotateX(Math.PI / 2);
    const stripe = new THREE.Mesh(stripeGeo, a.stripeMat);
    stripe.scale.set(1.006, 1, 1.006);
    stripe.position.y = -3.6;
    deckGroup.add(stripe);

    const deckPad = new THREE.Mesh(new THREE.BoxGeometry(34, 0.4, 30), a.deckMat);
    deckPad.position.set(-4, 0.28, 0);
    deckPad.receiveShadow = true;
    deckGroup.add(deckPad);

    const sideCoamGeo = new THREE.BoxGeometry(58, 0.75, 0.45);
    for (const zSide of [-15.2, 15.2]) {
      const c = new THREE.Mesh(sideCoamGeo, a.coamMat);
      c.position.set(-6, 0.35, zSide);
      c.castShadow = true;
      deckGroup.add(c);
    }

    // Deck plate, rails, landing marks and fittings
    const paint = (color, roughness = 0.6, metalness = 0.25) =>
      new THREE.MeshStandardMaterial({ color, roughness, metalness });
    const white = paint(0xe8edf2), grey = paint(0x69747e, 0.8), red = paint(0xb8392a), yellow = paint(0xf0b323);
    const add = (geo, mat, x, y, z, parent = deckGroup) => {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(x, y, z);
      m.castShadow = m.receiveShadow = true;
      parent.add(m);
      return m;
    };
    const slab = (depth, scale, y, mat) => {
      const geo = new THREE.ExtrudeGeometry(hullShape, { depth, bevelEnabled: false });
      geo.rotateX(Math.PI / 2);
      add(geo, mat, 0, y, 0).scale.set(scale, 1, scale);
    };
    slab(0.12, 0.975, 0.44, grey);
    slab(0.35, 1.028, -0.4, white); // sheer line
    for (const [r, mat] of [[11, yellow], [6, white]]) {
      const ring = new THREE.RingGeometry(r - 0.35, r, 64);
      ring.rotateX(-Math.PI / 2);
      add(ring, mat, 0, 0.53, 0);
    }
    add(new THREE.BoxGeometry(9, 0.04, 0.5), white, 0, 0.52, 0);
    add(new THREE.BoxGeometry(0.5, 0.04, 9), white, 0, 0.53, 0);
    const post = new THREE.CylinderGeometry(0.07, 0.07, 1.3, 6);
    for (const z of [-15, 15]) {
      for (const y of [1.1, 1.7]) add(new THREE.BoxGeometry(59, 0.09, 0.09), white, -6, y, z);
      for (let x = -35; x <= 23; x += 2.9) add(post, white, x, 1.05, z);
      for (let x = -32; x <= 20; x += 13) add(new THREE.CylinderGeometry(0.35, 0.45, 0.9, 10), yellow, x, 0.9, z * 0.93);
    }
    for (const z of [-5, 5]) {
      add(new THREE.CylinderGeometry(1.1, 1.3, 7, 16), white, 37, 3.9, z);
      add(new THREE.CylinderGeometry(1.18, 1.18, 1.2, 16), red, 37, 6.6, z);
    }
    for (const z of [-10.4, 10.4]) {
      const boat = add(new THREE.CapsuleGeometry(1.05, 3.6, 6, 12), paint(0xf06a1f), 30, 7.4, z);
      boat.rotation.z = Math.PI / 2;
    }
    add(new THREE.CylinderGeometry(0.55, 0.75, 7, 12), yellow, -33, 3.9, 0);
    add(new THREE.BoxGeometry(12, 0.6, 0.6), yellow, -28.5, 7.6, 0).rotation.z = 0.22;
    for (const [w, d, y] of [[9.7, 18.2, 2.2], [9.7, 18.2, 4.6], [7.4, 14.2, 8.6]]) {
      add(new THREE.BoxGeometry(w, 0.7, d), a.glassMat, w < 8 ? 30.4 : 30, y, 0);
    }

    // Bridge
    const bridgeGroup = new THREE.Group();
    bridgeGroup.position.set(30, 0, 0);
    const lowerHouse = new THREE.Mesh(new THREE.BoxGeometry(9.5, 6.2, 18), a.superMat);
    lowerHouse.position.y = 3.1;
    lowerHouse.castShadow = true;
    lowerHouse.receiveShadow = true;
    const upperDeck = new THREE.Mesh(new THREE.BoxGeometry(7.2, 4.2, 14), a.superMat);
    upperDeck.position.set(0.4, 8.3, 0);
    upperDeck.castShadow = true;
    const bridgeCab = new THREE.Mesh(new THREE.BoxGeometry(6.2, 3.0, 20), a.superMat);
    bridgeCab.position.set(-0.2, 11.8, 0);
    bridgeCab.castShadow = true;
    const bridgeWin = new THREE.Mesh(new THREE.BoxGeometry(6.4, 1.4, 19.2), a.glassMat);
    bridgeWin.position.set(-0.3, 12.1, 0);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.45, 7.5, 10), a.darkMetal);
    mast.position.set(0.5, 17.0, 0);
    const radarBar = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.35, 3.8), a.superMat);
    radarBar.position.set(0.5, 20.6, 0);
    bridgeGroup.add(lowerHouse, upperDeck, bridgeCab, bridgeWin, mast, radarBar);
    for (const zOff of [-3.2, 3.2]) {
      const dome = new THREE.Mesh(new THREE.SphereGeometry(0.95, 14, 12), a.superMat);
      dome.position.set(0.8, 14.1, zOff);
      bridgeGroup.add(dome);
    }
    deckGroup.add(bridgeGroup);

    for (const zOff of [-12.2, 12.2]) {
      const box = new THREE.Mesh(new THREE.BoxGeometry(8, 2.8, 3.0), a.contMat);
      box.position.set(-28, 1.4, zOff);
      box.castShadow = true;
      box.receiveShadow = true;
      deckGroup.add(box);
    }

    // Steel lattice towers (InstancedMesh)
    const corners = [[M, M], [-M, M], [-M, -M], [M, -M]];
    const towerHalf = 1.15;
    const bays = 9;
    const bayH = planeH / bays;
    const matrices = [];
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const addStrut = (pA, pB, r) => {
      const dir = new THREE.Vector3().subVectors(pB, pA);
      const len = dir.length();
      dummy.position.addVectors(pA, pB).multiplyScalar(0.5);
      dummy.quaternion.setFromUnitVectors(up, dir.normalize());
      dummy.scale.set(r, len, r);
      dummy.updateMatrix();
      matrices.push(dummy.matrix.clone());
    };
    for (const [cx, cy] of corners) {
      const base = toThreeVec([cx, cy, 0]);
      const legOffsets = [[-towerHalf, -towerHalf], [towerHalf, -towerHalf], [towerHalf, towerHalf], [-towerHalf, towerHalf]];
      for (const [ox, oz] of legOffsets) {
        addStrut(new THREE.Vector3(base.x + ox, 0, base.z + oz), new THREE.Vector3(base.x + ox, planeH + 2.0, base.z + oz), 0.22);
      }
      for (let b = 0; b < bays; b++) {
        const y0 = b * bayH;
        const y1 = (b + 1) * bayH;
        for (let s = 0; s < 4; s++) {
          const [ox0, oz0] = legOffsets[s];
          const [ox1, oz1] = legOffsets[(s + 1) % 4];
          const a0 = new THREE.Vector3(base.x + ox0, y0, base.z + oz0);
          const b0 = new THREE.Vector3(base.x + ox1, y0, base.z + oz1);
          const a1 = new THREE.Vector3(base.x + ox0, y1, base.z + oz0);
          const b1 = new THREE.Vector3(base.x + ox1, y1, base.z + oz1);
          addStrut(a1, b1, 0.13);
          addStrut(b % 2 === 0 ? a0 : b0, b % 2 === 0 ? b1 : a1, 0.10);
        }
      }
    }
    const towerInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8), a.steelMat, matrices.length);
    towerInst.castShadow = true;
    towerInst.receiveShadow = true;
    matrices.forEach((m, i) => towerInst.setMatrixAt(i, m));
    towerInst.instanceMatrix.needsUpdate = true;
    deckGroup.add(towerInst);

    const span = M * 2;
    const railX = new THREE.BoxGeometry(span + 2.4, 0.95, 1.1);
    const railZ = new THREE.BoxGeometry(1.1, 0.95, span + 2.4);
    for (const r of [
      { geo: railX, p: [0, M, planeH] },
      { geo: railX, p: [0, -M, planeH] },
      { geo: railZ, p: [M, 0, planeH] },
      { geo: railZ, p: [-M, 0, planeH] },
    ]) {
      const m = new THREE.Mesh(r.geo, a.beamMat);
      toThreeVec(r.p, m.position);
      m.castShadow = true;
      m.receiveShadow = true;
      deckGroup.add(m);
    }
    const beaconGeo = new THREE.SphereGeometry(0.32, 10, 8);
    for (const [cx, cy] of corners) {
      const b = new THREE.Mesh(beaconGeo, a.beaconMat);
      toThreeVec([cx, cy, planeH + 2.4], b.position);
      deckGroup.add(b);
    }

    // Cables & Carriages
    const cableMeshes = [];
    const cableMats = [];
    const carriageGroups = [];
    const carriageBodyGeo = new THREE.BoxGeometry(1.5, 1.25, 1.5);
    const winchGeo = new THREE.CylinderGeometry(0.45, 0.45, 1.0, 12);
    for (let i = 0; i < 4; i++) {
      const isX = i < 2;
      const geo = new THREE.CylinderGeometry(0.20, 0.20, span, 14);
      if (isX) geo.rotateX(Math.PI / 2);
      else geo.rotateZ(Math.PI / 2);
      const mat = new THREE.MeshStandardMaterial({
        map: a.cableMaps.map,
        normalMap: a.cableMaps.normalMap,
        normalScale: new THREE.Vector2(1.25, 1.25),
        roughnessMap: a.cableMaps.roughnessMap,
        roughness: 1.0,
        color: 0xc2ccd4,
        metalness: 0.86,
        emissive: 0x000000,
        emissiveIntensity: 1.1,
      });
      const cableMesh = new THREE.Mesh(geo, mat);
      cableMesh.castShadow = true;
      deckGroup.add(cableMesh);
      cableMeshes.push(cableMesh);
      cableMats.push(mat);

      const pair = [];
      for (const side of [-1, 1]) {
        const cg = new THREE.Group();
        const body = new THREE.Mesh(carriageBodyGeo, a.carriageMat);
        body.castShadow = true;
        cg.add(body);
        const drum = new THREE.Mesh(winchGeo, a.winchMat);
        drum.position.y = 0.65;
        if (isX) drum.rotation.z = Math.PI / 2;
        else drum.rotation.x = Math.PI / 2;
        cg.add(drum);
        cg.userData.side = side;
        cg.userData.isX = isX;
        deckGroup.add(cg);
        pair.push(cg);
      }
      carriageGroups.push(pair);
    }

    // Human target ring on deck cable plane (visible in Play vs AI mode)
    const targetRing = new THREE.Mesh(
      new THREE.RingGeometry(2.7, 3.3, 36),
      new THREE.MeshBasicMaterial({ color: 0x4cc9f0, transparent: true, opacity: 0.65, side: THREE.DoubleSide }),
    );
    targetRing.rotation.x = -Math.PI / 2;
    targetRing.position.y = planeH + 0.08;
    targetRing.visible = false;
    deckGroup.add(targetRing);

    // Detailed Booster
    const { radius, length, com_height, hook_height, hook_tip_radius } = this.g;
    const hullMesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 32), a.boosterMat);
    hullMesh.position.y = length / 2 - com_height;
    hullMesh.castShadow = true;
    hullMesh.receiveShadow = true;
    boosterGroup.add(hullMesh);

    const cap = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 24, 12, 0, Math.PI * 2, 0, Math.PI * 0.5),
      a.capMat,
    );
    cap.scale.set(1, 0.55, 1);
    cap.position.y = length - com_height;
    cap.castShadow = true;
    boosterGroup.add(cap);

    const finY = length - com_height - 3.6;
    const finBoxGeo = new THREE.BoxGeometry(2.3, 0.28, 1.8);
    const finRimGeo = new THREE.BoxGeometry(2.4, 0.4, 0.18);
    for (let k = 0; k < 4; k++) {
      const finHolder = new THREE.Group();
      finHolder.position.y = finY;
      finHolder.rotation.y = Math.PI / 4 + (k * Math.PI) / 2;
      const pad = new THREE.Mesh(finBoxGeo, a.finMat);
      pad.position.set(radius + 1.15, 0, 0);
      pad.castShadow = true;
      finHolder.add(pad);
      for (const zOff of [-0.85, 0, 0.85]) {
        const rib = new THREE.Mesh(finRimGeo, a.finMat);
        rib.position.set(radius + 1.15, 0, zOff);
        finHolder.add(rib);
      }
      boosterGroup.add(finHolder);
    }

    const hookMats = [];
    const hookY = hook_height - com_height;
    const armLen = hook_tip_radius - radius + 0.35;
    const armCenter = (radius + hook_tip_radius) / 2 - 0.12;
    for (let i = 0; i < 4; i++) {
      const [nx, ny] = OUTWARD[i];
      const hg = new THREE.Group();
      const mat = new THREE.MeshStandardMaterial({
        color: 0x3ec6f0, roughness: 0.3, metalness: 0.65, emissive: 0x000000, emissiveIntensity: 0.35,
      });
      hookMats.push(mat);
      const isX = Math.abs(nx) > 0.5;
      const arm = new THREE.Mesh(
        isX ? new THREE.BoxGeometry(armLen, 0.52, 0.55) : new THREE.BoxGeometry(0.55, 0.52, armLen),
        mat,
      );
      toThreeVec([nx * armCenter, ny * armCenter, hookY + 0.26], arm.position);
      arm.castShadow = true;

      // Upper diagonal tension brace from hull down to hook arm (leaves underside bearing surface clear)
      const pHull = toThreeVec([nx * (radius - 0.05), ny * (radius - 0.05), hookY + 1.05]);
      const pTip = toThreeVec([nx * (hook_tip_radius - 0.18), ny * (hook_tip_radius - 0.18), hookY + 0.36]);
      const braceDir = new THREE.Vector3().subVectors(pTip, pHull);
      const gusset = new THREE.Mesh(new THREE.BoxGeometry(0.32, braceDir.length(), 0.40), mat);
      gusset.position.addVectors(pHull, pTip).multiplyScalar(0.5);
      gusset.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), braceDir.normalize());
      gusset.castShadow = true;

      // Downward-pointing hook lip at hook_tip_radius to catch around the cable
      const tip = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.85, 0.55), mat);
      if (!isX) tip.rotation.y = Math.PI / 2;
      toThreeVec([nx * hook_tip_radius, ny * hook_tip_radius, hookY - 0.16], tip.position);
      tip.castShadow = true;
      hg.add(arm, gusset, tip);
      boosterGroup.add(hg);
    }

    const legGeo = new THREE.BoxGeometry(0.45, 7.2, 0.85);
    for (let k = 0; k < 4; k++) {
      const ang = Math.PI / 4 + (k * Math.PI) / 2;
      const leg = new THREE.Mesh(legGeo, a.legMat);
      leg.position.set(Math.cos(ang) * (radius + 0.1), -com_height + 4.0, Math.sin(ang) * (radius + 0.1));
      leg.rotation.y = -ang;
      leg.castShadow = true;
      boosterGroup.add(leg);
    }

    const bellGeo = new THREE.LatheGeometry([
      new THREE.Vector2(0.18, 0.0),
      new THREE.Vector2(0.32, -0.35),
      new THREE.Vector2(0.44, -0.95),
      new THREE.Vector2(0.48, -1.25),
    ], 14);
    const baseY = -com_height;
    const centerBell = new THREE.Mesh(bellGeo, a.bellMat);
    centerBell.position.y = baseY;
    boosterGroup.add(centerBell);
    for (let k = 0; k < 8; k++) {
      const ang = (k * Math.PI) / 4;
      const bell = new THREE.Mesh(bellGeo, a.bellMat);
      bell.position.set(Math.cos(ang) * 1.45, baseY, Math.sin(ang) * 1.45);
      boosterGroup.add(bell);
    }

    // Flame & Particles
    const flameGroup = new THREE.Group();
    flameGroup.position.y = -com_height - 1.1;
    const coreGeo = new THREE.ConeGeometry(1.15, 7.5, 18, 1, true);
    coreGeo.rotateX(Math.PI);
    coreGeo.translate(0, -3.75, 0);
    const flameCore = new THREE.Mesh(coreGeo, new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.6, 1.75, 0.22), transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
    }));
    flameCore.userData.noAO = true;
    const outerGeo = new THREE.ConeGeometry(2.1, 14.5, 20, 1, true);
    outerGeo.rotateX(Math.PI);
    outerGeo.translate(0, -7.25, 0);
    const flameOuter = new THREE.Mesh(outerGeo, new THREE.MeshBasicMaterial({
      color: new THREE.Color(1.7, 0.9, 0.03), transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
    }));
    flameOuter.userData.noAO = true;
    const volPlumeGeo = new THREE.ConeGeometry(3.8, 18.0, 16, 1, true);
    volPlumeGeo.rotateX(Math.PI);
    volPlumeGeo.translate(0, -9.0, 0);
    const volPlume = new THREE.Mesh(volPlumeGeo, new THREE.MeshBasicMaterial({
      color: new THREE.Color(1.0, 0.72, 0.1), transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    }));
    volPlume.userData.noAO = true;
    flameGroup.add(flameCore, flameOuter, volPlume);

    let engineLight = null;
    if (withDynamicLight) {
      engineLight = new THREE.PointLight(0xffc22e, 18, 70, 1.4);
      engineLight.position.set(0, -3.5, 0);
      flameGroup.add(engineLight);
    }
    boosterGroup.add(flameGroup);

    const smokePool = this._createParticlePool(110, a.spriteTex, 0xcfd6dc, 4.4, 0.34);
    const sprayPool = this._createParticlePool(110, a.spriteTex, 0xe8f4fa, 5.2, 0.28);
    root.add(smokePool.points, sprayPool.points);

    // Bisected crash debris (shown when outcome > 1)
    const debrisGroup = new THREE.Group();
    debrisGroup.visible = false;
    root.add(debrisGroup);

    const cutCapMat = new THREE.MeshStandardMaterial({ color: 0x181c20, roughness: 0.8, metalness: 0.4 });
    const upperLen = length * 0.48;
    const lowerLen = length * 0.52;

    // Upper booster section (tank top + nose + grid fins)
    const upperPiece = new THREE.Group();
    const upperBody = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius * 0.98, upperLen, 28), a.capMat);
    upperBody.castShadow = true;
    const upperCap = new THREE.Mesh(new THREE.SphereGeometry(radius, 24, 12, 0, Math.PI * 2, 0, Math.PI * 0.5), a.capMat);
    upperCap.scale.set(1, 0.55, 1);
    upperCap.position.y = upperLen / 2;
    const upperBulkhead = new THREE.Mesh(new THREE.CircleGeometry(radius * 0.97, 24), cutCapMat);
    upperBulkhead.rotation.x = Math.PI / 2;
    upperBulkhead.position.y = -upperLen / 2;
    upperPiece.add(upperBody, upperCap, upperBulkhead);
    for (let k = 0; k < 4; k++) {
      const fin = new THREE.Mesh(finBoxGeo, a.finMat);
      const ang = Math.PI / 4 + (k * Math.PI) / 2;
      fin.position.set(Math.cos(ang) * (radius + 1.1), upperLen / 2 - 3.6, -Math.sin(ang) * (radius + 1.1));
      fin.rotation.y = ang;
      upperPiece.add(fin);
    }
    debrisGroup.add(upperPiece);

    // Lower booster section (soot tank + strakes + 9 engine bells)
    const lowerPiece = new THREE.Group();
    const lowerBody = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.98, radius, lowerLen, 28), a.boosterMat);
    lowerBody.castShadow = true;
    const lowerBulkhead = new THREE.Mesh(new THREE.CircleGeometry(radius * 0.97, 24), cutCapMat);
    lowerBulkhead.rotation.x = -Math.PI / 2;
    lowerBulkhead.position.y = lowerLen / 2;
    lowerPiece.add(lowerBody, lowerBulkhead);
    for (let k = 0; k < 4; k++) {
      const ang = Math.PI / 4 + (k * Math.PI) / 2;
      const leg = new THREE.Mesh(legGeo, a.legMat);
      leg.position.set(Math.cos(ang) * (radius + 0.1), -lowerLen / 2 + 4.0, Math.sin(ang) * (radius + 0.1));
      leg.rotation.y = -ang;
      lowerPiece.add(leg);
    }
    const cBell = new THREE.Mesh(bellGeo, a.bellMat);
    cBell.position.y = -lowerLen / 2;
    lowerPiece.add(cBell);
    for (let k = 0; k < 8; k++) {
      const ang = (k * Math.PI) / 4;
      const bell = new THREE.Mesh(bellGeo, a.bellMat);
      bell.position.set(Math.cos(ang) * 1.45, -lowerLen / 2, Math.sin(ang) * 1.45);
      lowerPiece.add(bell);
    }
    debrisGroup.add(lowerPiece);

    const pieces = [
      {
        mesh: upperPiece,
        localOffsetY: length - upperLen / 2 - com_height,
        vel: new THREE.Vector3(),
        angVel: new THREE.Vector3(),
        splashed: false,
      },
      {
        mesh: lowerPiece,
        localOffsetY: lowerLen / 2 - com_height,
        vel: new THREE.Vector3(),
        angVel: new THREE.Vector3(),
        splashed: false,
      },
    ];

    const shardGeo = new THREE.BoxGeometry(1.4, 2.2, 0.35);
    for (let k = 0; k < 4; k++) {
      const shard = new THREE.Mesh(shardGeo, k % 2 === 0 ? a.finMat : a.coamMat);
      shard.castShadow = true;
      debrisGroup.add(shard);
      pieces.push({
        mesh: shard,
        localOffsetY: lowerLen - com_height,
        radialAngle: (k * Math.PI) / 2 + 0.4,
        vel: new THREE.Vector3(),
        angVel: new THREE.Vector3(),
        splashed: false,
      });
    }

    const flashMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(3.2, 1.35, 0.25),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const crashFlash = new THREE.Mesh(new THREE.SphereGeometry(3.5, 16, 12), flashMat);
    crashFlash.userData.noAO = true;
    debrisGroup.add(crashFlash);

    return {
      root,
      deckGroup,
      boosterGroup,
      debrisGroup,
      pieces,
      crashFlash,
      flashMat,
      flashLife: 0,
      broken: false,
      cableMeshes,
      cableMats,
      carriageGroups,
      hookMats,
      flameGroup,
      flameCore,
      flameOuter,
      engineLight,
      smokePool,
      sprayPool,
      targetRing,
      active: false,
    };
  }

  _createParticlePool(count, map, color, size, opacity) {
    const pos = new Float32Array(count * 3);
    const vel = new Float32Array(count * 3);
    const life = new Float32Array(count);
    for (let i = 0; i < count; i++) pos[i * 3 + 1] = -999;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.PointsMaterial({
      map, color, size, transparent: true, opacity, depthWrite: false, sizeAttenuation: true,
    });
    const points = new THREE.Points(geo, mat);
    points.frustumCulled = false;
    return { count, pos, vel, life, cursor: 0, geo, points };
  }

  _spawnParticle(pool, x, y, z, vx, vy, vz, ttl) {
    const i = pool.cursor;
    pool.cursor = (pool.cursor + 1) % pool.count;
    const i3 = i * 3;
    pool.pos[i3] = x;
    pool.pos[i3 + 1] = y;
    pool.pos[i3 + 2] = z;
    pool.vel[i3] = vx;
    pool.vel[i3 + 1] = vy;
    pool.vel[i3 + 2] = vz;
    pool.life[i] = ttl;
  }

  _stepParticles(pool, dt, gravityY) {
    const { count, pos, vel, life } = pool;
    for (let i = 0; i < count; i++) {
      if (life[i] <= 0) {
        pos[i * 3 + 1] = -999;
        continue;
      }
      life[i] -= dt;
      const i3 = i * 3;
      vel[i3 + 1] += gravityY * dt;
      vel[i3] *= 0.985;
      vel[i3 + 2] *= 0.985;
      pos[i3] += vel[i3] * dt;
      pos[i3 + 1] += vel[i3 + 1] * dt;
      pos[i3 + 2] += vel[i3 + 2] * dt;
    }
    pool.geo.attributes.position.needsUpdate = true;
  }

  setSplitMode(enabled) {
    this.splitMode = Boolean(enabled);
    this.resize();
  }

  setSeaPreset(name) {
    const p = SEA_PARAMS[name] || SEA_PARAMS.calm;
    this.oceanUniforms.uWaveAmp.value = p.amp;
    this.oceanUniforms.uChop.value = p.chop;
    this.oceanUniforms.uFoam.value = p.foam;
  }

  setWaveParams(heave = 0, wind = 0) {
    const h = Math.max(0, Number(heave) || 0);
    const w = Math.max(0, Number(wind) || 0);
    const severity = Math.min(1.25, Math.max(h / 1.8, w / 22));
    this.oceanUniforms.uWaveAmp.value = 0.06 + severity * 1.45;
    this.oceanUniforms.uChop.value = Math.min(1.0, 0.22 + severity * 0.78);
    this.oceanUniforms.uFoam.value = Math.min(0.95, 0.04 + severity * 0.8);
  }

  setCameraPreset(name) {
    this.camMode = name;
    this.controls.autoRotate = name === "orbit";
    this.controls.autoRotateSpeed = 0.65;
    this.controls.enabled = name !== "onboard";
    const preset = CAMERA_PRESETS[name] || CAMERA_PRESETS.follow;
    if (name === "follow") {
      this.camera.position.set(
        this.followTarget.x + preset.pos[0],
        this.followTarget.y + (preset.pos[1] - preset.target[1]),
        this.followTarget.z + preset.pos[2],
      );
      this.controls.target.copy(this.followTarget);
    } else if (name === "onboard") {
      this._updateOnboardCamera();
      return;
    } else {
      this.camera.position.set(...preset.pos);
      this.controls.target.set(...preset.target);
    }
    this.controls.update();
  }

  _updateOnboardCamera() {
    const rig = this.rigs?.[0];
    if (!rig) return;
    if (rig.broken) {
      const upper = rig.pieces[0].mesh;
      upper.updateMatrixWorld(true);
      this._tmpOnboardPos.set(this.g.radius + 1.25, 2.0, 1.25).applyMatrix4(upper.matrixWorld);
      this._tmpOnboardLook.set(0.2, -16.0, 0.0).applyMatrix4(upper.matrixWorld);
    } else {
      rig.boosterGroup.updateMatrixWorld(true);
      const localY = this.g.length - this.g.com_height - 4.2;
      this._tmpOnboardPos.set(this.g.radius + 1.25, localY, 1.25).applyMatrix4(rig.boosterGroup.matrixWorld);
      this._tmpOnboardLook.set(0.2, -this.g.com_height - 8.0, 0.0).applyMatrix4(rig.boosterGroup.matrixWorld);
    }
    this.camera.position.copy(this._tmpOnboardPos);
    this.camera.lookAt(this._tmpOnboardLook);
    this.controls.target.copy(this._tmpOnboardLook);
  }

  screenToCablePlane(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const halfW = this.splitMode ? rect.width * 0.5 : rect.width;
    const localX = clientX - rect.left;
    if (this.splitMode && localX > halfW) return null;
    const ndcX = (localX / halfW) * 2 - 1;
    const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;
    this._raycaster.setFromCamera({ x: ndcX, y: ndcY }, this.camera);
    if (!this._raycaster.ray.intersectPlane(this._plane, this._hitPt)) return null;
    // Map Three.js (X, Z) back to physics deck (x, y)
    return {
      cx: THREE.MathUtils.clamp(this._hitPt.x, -8.5, 8.5),
      cy: THREE.MathUtils.clamp(-this._hitPt.z, -8.5, 8.5),
    };
  }

  _updateRig(rig, envState, viewOverride = null, humanTarget = null) {
    if (!envState) {
      rig.active = false;
      return;
    }
    rig.active = true;
    const poseSrc = viewOverride || envState;
    toThreeVec(poseSrc.deckPos, rig.deckGroup.position);
    toThreeQuat(poseSrc.deckQuat, rig.deckGroup.quaternion);

    const planeH = this.g.plane_height;
    const M = this.g.travel_max;
    const limitKn = this.g.load_limit / 1000;

    for (let i = 0; i < 4; i++) {
      const [nx, ny] = OUTWARD[i];
      const d = envState.cables[i];
      toThreeVec([nx * d, ny * d, planeH], rig.cableMeshes[i].position);
      for (const cg of rig.carriageGroups[i]) {
        const s = cg.userData.side;
        const px = cg.userData.isX ? nx * d : s * M;
        const py = cg.userData.isX ? s * M : ny * d;
        toThreeVec([px, py, planeH], cg.position);
      }
      const on = envState.engaged[i];
      const loadFrac = Math.min(1, envState.tensions[i] / limitKn);
      if (on) {
        rig.cableMats[i].color.setHex(loadFrac > 0.8 ? 0xff7052 : 0x52e088);
        rig.cableMats[i].emissive.setHex(loadFrac > 0.8 ? 0x551100 : 0x0b401e);
        rig.hookMats[i].color.setHex(0x52e088);
        rig.hookMats[i].emissive.setHex(0x0d4022);
      } else {
        rig.cableMats[i].color.setHex(0xd2dbe2);
        rig.cableMats[i].emissive.setHex(0x000000);
        rig.hookMats[i].color.setHex(0x3ec6f0);
        rig.hookMats[i].emissive.setHex(0x000000);
      }
    }

    if (humanTarget) {
      rig.targetRing.visible = true;
      rig.targetRing.position.set(humanTarget.cx, planeH + 0.08, -humanTarget.cy);
      const s = humanTarget.gap / 3.0;
      rig.targetRing.scale.set(s, s, 1);
    } else {
      rig.targetRing.visible = false;
    }

    toThreeVec(poseSrc.pos, rig.boosterGroup.position);
    toThreeQuat(poseSrc.quat, rig.boosterGroup.quaternion);

    const crashed = envState.outcome > 1;
    if (crashed && !rig.broken) {
      this._triggerBreakup(rig, envState);
    } else if (!crashed && rig.broken) {
      rig.broken = false;
      rig.boosterGroup.visible = true;
      rig.debrisGroup.visible = false;
      rig.flashLife = 0;
    }

    const engineOn = Boolean(envState.engineOn) && !rig.broken;
    rig.flameGroup.visible = engineOn;
    if (rig.engineLight) {
      rig.engineLight.intensity = engineOn ? 18 + Math.random() * 6 : 0;
    }
  }

  _triggerBreakup(rig, envState) {
    rig.broken = true;
    rig.boosterGroup.visible = false;
    rig.debrisGroup.visible = true;
    rig.boosterGroup.updateMatrixWorld(true);

    const baseVel = toThreeVec(envState.vel, new THREE.Vector3());
    const q = rig.boosterGroup.quaternion;
    const splitWorld = this._tmpBase.set(0, this.g.length * 0.52 - this.g.com_height, 0).applyMatrix4(rig.boosterGroup.matrixWorld);

    rig.crashFlash.position.copy(splitWorld);
    rig.crashFlash.scale.setScalar(1);
    rig.flashMat.opacity = 0.95;
    rig.flashLife = 0.55;

    for (let idx = 0; idx < rig.pieces.length; idx++) {
      const p = rig.pieces[idx];
      p.splashed = false;
      p.mesh.position.set(0, p.localOffsetY, 0).applyMatrix4(rig.boosterGroup.matrixWorld);
      p.mesh.quaternion.copy(q);

      if (idx === 0) {
        // Upper section kicks up and sideways away from the tower
        p.vel.copy(baseVel).add(new THREE.Vector3(6.5, 4.5, 5.5));
        p.angVel.set(0.65, 0.25, -0.85);
      } else if (idx === 1) {
        // Lower section kicks opposite and drops faster
        p.vel.copy(baseVel).add(new THREE.Vector3(-6.0, -2.5, -5.0));
        p.angVel.set(-0.75, -0.35, 0.9);
      } else {
        const ang = p.radialAngle ?? idx;
        p.vel.copy(baseVel).add(new THREE.Vector3(Math.cos(ang) * 14, 4 + Math.random() * 6, Math.sin(ang) * 14));
        p.angVel.set((Math.random() - 0.5) * 4, (Math.random() - 0.5) * 4, (Math.random() - 0.5) * 4);
      }
    }

    for (let k = 0; k < 24; k++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 4 + Math.random() * 14;
      this._spawnParticle(
        rig.smokePool,
        splitWorld.x + (Math.random() - 0.5) * 3,
        splitWorld.y + (Math.random() - 0.5) * 3,
        splitWorld.z + (Math.random() - 0.5) * 3,
        Math.cos(ang) * spd,
        2 + Math.random() * 9,
        Math.sin(ang) * spd,
        1.6 + Math.random() * 1.1,
      );
    }
  }

  update(envs, opts = {}) {
    const env0 = Array.isArray(envs) ? envs[0] : envs;
    const env1 = Array.isArray(envs) ? envs[1] : null;
    if (!env0) return;

    const fairView = Boolean(opts.fairView && env0.sensed);
    this._updateRig(this.rigs[0], env0, fairView ? env0.sensed : null, opts.humanTarget ?? null);
    this._updateRig(this.rigs[1], env1, null, null);

    const hookWorldY = this.rigs[0].boosterGroup.position.y + (this.g.hook_height - this.g.com_height);
    const desiredY = THREE.MathUtils.lerp(this.g.plane_height, Math.max(this.g.plane_height - 2, hookWorldY), 0.45);
    this.latestDesiredTarget.set(
      this.rigs[0].boosterGroup.position.x * 0.65,
      desiredY,
      this.rigs[0].boosterGroup.position.z * 0.65,
    );
    if (env0.t === 0 && this.camMode === "follow") {
      this._tmpDelta.subVectors(this.latestDesiredTarget, this.followTarget);
      this.followTarget.copy(this.latestDesiredTarget);
      this.camera.position.add(this._tmpDelta);
      this.controls.target.add(this._tmpDelta);
    }
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.renderer.setSize(w, h, false);
    }
    if (this.composer) {
      this.composer.setSize(w, h);
    }
    const viewW = this.splitMode ? Math.max(1, w * 0.5) : w;
    this.camera.aspect = viewW / h;
    this.camera.updateProjectionMatrix();
  }

  _stepRigEffects(rig, dt, simRunning) {
    if (!rig.active) return;
    if (rig.flameGroup.visible) {
      const f1 = 0.88 + Math.random() * 0.25;
      const f2 = 0.92 + Math.random() * 0.2;
      rig.flameCore.scale.set(f2, f1, f2);
      rig.flameOuter.scale.set(f2, 0.9 + Math.random() * 0.28, f2);
      if (simRunning) {
        rig.boosterGroup.updateMatrixWorld(true);
        const basePos = this._tmpBase.set(0, -this.g.com_height - 2.0, 0).applyMatrix4(rig.boosterGroup.matrixWorld);
        for (let k = 0; k < 2; k++) {
          this._spawnParticle(
            rig.smokePool,
            basePos.x + (Math.random() - 0.5) * 2.2,
            basePos.y - Math.random() * 2.5,
            basePos.z + (Math.random() - 0.5) * 2.2,
            (Math.random() - 0.5) * 4.5,
            -8 - Math.random() * 6,
            (Math.random() - 0.5) * 4.5,
            1.4 + Math.random() * 0.9,
          );
        }
        if (basePos.y < 36) {
          const deckY = Math.max(0.6, rig.deckGroup.position.y + 0.5);
          for (let k = 0; k < 2; k++) {
            const ang = Math.random() * Math.PI * 2;
            const spd = 9 + Math.random() * 14;
            this._spawnParticle(
              rig.sprayPool,
              basePos.x + Math.cos(ang) * 2.0,
              deckY + Math.random() * 1.4,
              basePos.z + Math.sin(ang) * 2.0,
              Math.cos(ang) * spd,
              2.5 + Math.random() * 4.5,
              Math.sin(ang) * spd,
              0.9 + Math.random() * 0.7,
            );
          }
        }
      }
    }
    this._stepParticles(rig.smokePool, dt, 2.2);
    this._stepParticles(rig.sprayPool, dt, -3.5);

    if (rig.broken) {
      if (rig.flashLife > 0) {
        rig.flashLife = Math.max(0, rig.flashLife - dt);
        const f = 1 - rig.flashLife / 0.55;
        rig.crashFlash.scale.setScalar(1 + f * 3.8);
        rig.flashMat.opacity = Math.max(0, 0.95 * (1 - f));
      } else {
        rig.flashMat.opacity = 0;
      }

      const dQ = new THREE.Quaternion();
      const euler = new THREE.Euler();
      for (const p of rig.pieces) {
        if (p.mesh.position.y > -1.2) {
          p.vel.y -= 9.81 * dt;
          p.mesh.position.addScaledVector(p.vel, dt);
          euler.set(p.angVel.x * dt, p.angVel.y * dt, p.angVel.z * dt);
          dQ.setFromEuler(euler);
          p.mesh.quaternion.multiply(dQ).normalize();

          if (Math.random() < 0.45) {
            this._spawnParticle(
              rig.smokePool,
              p.mesh.position.x,
              p.mesh.position.y,
              p.mesh.position.z,
              (Math.random() - 0.5) * 2,
              1.5,
              (Math.random() - 0.5) * 2,
              1.1,
            );
          }

          if (p.mesh.position.y <= -1.2 && !p.splashed) {
            p.splashed = true;
            for (let k = 0; k < 16; k++) {
              const ang = Math.random() * Math.PI * 2;
              const spd = 4 + Math.random() * 12;
              this._spawnParticle(
                rig.sprayPool,
                p.mesh.position.x + Math.cos(ang) * 1.5,
                -0.8,
                p.mesh.position.z + Math.sin(ang) * 1.5,
                Math.cos(ang) * spd,
                4 + Math.random() * 9,
                Math.sin(ang) * spd,
                1.0 + Math.random() * 0.6,
              );
            }
            p.vel.multiplyScalar(0.35);
          }
        } else if (p.mesh.position.y > -20) {
          p.vel.x *= 0.92;
          p.vel.z *= 0.92;
          p.vel.y = Math.max(-2.6, p.vel.y * 0.88 - 1.5 * dt);
          p.mesh.position.addScaledVector(p.vel, dt);
          p.angVel.multiplyScalar(0.94);
          euler.set(p.angVel.x * dt, p.angVel.y * dt, p.angVel.z * dt);
          dQ.setFromEuler(euler);
          p.mesh.quaternion.multiply(dQ).normalize();
        }
      }
    }
  }

  render(dt = 1 / 60, simRunning = true) {
    this.elapsedTime += dt;
    this.oceanUniforms.uTime.value = this.elapsedTime;
    if (this.waterNormal) {
      this.waterNormal.offset.set(this.elapsedTime * 0.035, this.elapsedTime * 0.02);
    }

    this._stepRigEffects(this.rigs[0], dt, simRunning);
    if (this.splitMode) {
      this._stepRigEffects(this.rigs[1], dt, simRunning);
    }

    if (this.camMode === "onboard") {
      this._updateOnboardCamera();
    } else if (this.camMode === "follow" && this.latestDesiredTarget) {
      this.prevFollowTarget.copy(this.followTarget);
      const alpha = 1 - Math.exp(-4.5 * dt);
      this.followTarget.lerp(this.latestDesiredTarget, alpha);
      this._tmpDelta.subVectors(this.followTarget, this.prevFollowTarget);
      this.camera.position.add(this._tmpDelta);
      this.controls.target.add(this._tmpDelta);
      this.controls.update();
    } else {
      this.controls.update();
    }

    const w = this.canvas.clientWidth || this.canvas.width;
    const h = this.canvas.clientHeight || this.canvas.height;
    if (!this.splitMode || !this.rigs[1].active) {
      this.rigs[0].root.visible = true;
      this.rigs[1].root.visible = false;
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, w, h);
      if (this.composer) {
        this.composer.render(dt);
      } else {
        this.renderer.render(this.scene, this.camera);
      }
    } else {
      const halfW = Math.floor(w * 0.5);
      this.renderer.setScissorTest(true);

      this.renderer.setViewport(0, 0, halfW, h);
      this.renderer.setScissor(0, 0, halfW, h);
      this.rigs[0].root.visible = true;
      this.rigs[1].root.visible = false;
      this.renderer.render(this.scene, this.camera);

      this.renderer.setViewport(halfW, 0, w - halfW, h);
      this.renderer.setScissor(halfW, 0, w - halfW, h);
      this.rigs[0].root.visible = false;
      this.rigs[1].root.visible = true;
      this.renderer.render(this.scene, this.camera);

      this.renderer.setScissorTest(false);
    }
  }
}
