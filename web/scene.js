import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Sky } from "three/addons/objects/Sky.js";
import { makeBoosterTexture, makeCableTexture, makeDeckTexture, makeSoftSpriteTexture } from "./textures.js";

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
  follow: { pos: [42, 62, 46], target: [0, 46, 0] },
  overview: { pos: [78, 66, 86], target: [0, 38, 0] },
  close: { pos: [19, 55, 22], target: [0, 45, 0] },
  side: { pos: [0, 50, 96], target: [0, 44, 0] },
};

export class RealisticScene {
  constructor(canvas, geometry) {
    this.canvas = canvas;
    this.g = geometry;
    this.camMode = "follow";
    this.followTarget = new THREE.Vector3(0, geometry.plane_height + 10, 0);
    this.prevFollowTarget = this.followTarget.clone();
    this.latestDesiredTarget = this.followTarget.clone();
    this._tmpBase = new THREE.Vector3();
    this._tmpDelta = new THREE.Vector3();
    this.presetName = "calm";
    this.elapsedTime = 0;

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.95;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0xc3d9ea, 0.0011);

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.5, 1400);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 320;
    this.controls.minDistance = 10;
    this.controls.maxPolarAngle = Math.PI * 0.495;

    // 1. Daylight sky, sun, shadows and reflective materials
    this._setupSkyAndLighting();

    // 2. Animated ocean, rougher for harsher presets
    this._buildOcean();

    // 3. Ship hull, deck markings, bridge, and steel lattice towers + 5. Cables/carriages
    this.deckGroup = new THREE.Group();
    this.scene.add(this.deckGroup);
    this._buildShipAndTowers();
    this._buildCablesAndCarriages();

    // 4. Detailed booster + 6. Layered flame, glow, smoke and deck spray
    this.boosterGroup = new THREE.Group();
    this.scene.add(this.boosterGroup);
    this._buildBooster();
    this._buildFlameAndParticles();

    // 7. Default closer follow camera
    this.setCameraPreset("follow");
    this.resize();
  }

  _setupSkyAndLighting() {
    const sky = new Sky();
    sky.scale.setScalar(4500);
    this.scene.add(sky);

    const uniforms = sky.material.uniforms;
    uniforms.turbidity.value = 3.2;
    uniforms.rayleigh.value = 1.6;
    uniforms.mieCoefficient.value = 0.004;
    uniforms.mieDirectionalG.value = 0.82;

    const sunVec = new THREE.Vector3();
    const phi = THREE.MathUtils.degToRad(90 - 34); // 34 deg sun elevation
    const theta = THREE.MathUtils.degToRad(142);
    sunVec.setFromSphericalCoords(1, phi, theta);
    uniforms.sunPosition.value.copy(sunVec);
    this.sunDir = sunVec.clone().normalize();

    // Generate PBR environment reflection cubemap directly from the daylight sky
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const envScene = new THREE.Scene();
    const envSky = new Sky();
    envSky.scale.setScalar(100);
    Object.keys(uniforms).forEach((k) => {
      envSky.material.uniforms[k].value = uniforms[k].value;
    });
    envScene.add(envSky);
    this.scene.environment = pmrem.fromScene(envScene, 0.02).texture;
    this.scene.environmentIntensity = 0.9;
    pmrem.dispose();

    const hemi = new THREE.HemisphereLight(0xcbe8ff, 0x1c3c52, 0.85);
    this.scene.add(hemi);

    this.sunLight = new THREE.DirectionalLight(0xfff6e8, 2.75);
    this.sunLight.position.copy(this.sunDir).multiplyScalar(140);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 20;
    this.sunLight.shadow.camera.far = 280;
    const d = 56;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d + 20;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.04;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);
    this.sunLight.target.position.set(0, 22, 0);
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

    const mat = new THREE.MeshStandardMaterial({
      color: 0x0b364d,
      roughness: 0.16,
      metalness: 0.35,
      envMapIntensity: 1.35,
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
            // 4 directional swells for natural maritime sea state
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
          // Subtle hull wake collar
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

  _buildShipAndTowers() {
    const M = this.g.travel_max; // 12 m
    const planeH = this.g.plane_height; // 45 m

    // 3a. Marine hull (x: -36..+44 m, beam: 34 m)
    const hullShape = new THREE.Shape();
    hullShape.moveTo(-36, -15.5);
    hullShape.lineTo(24, -15.5);
    hullShape.quadraticCurveTo(39, -12.5, 45, 0);
    hullShape.quadraticCurveTo(39, 12.5, 24, 15.5);
    hullShape.lineTo(-36, 15.5);
    hullShape.closePath();

    const hullGeo = new THREE.ExtrudeGeometry(hullShape, {
      depth: 5.5,
      bevelEnabled: true,
      bevelThickness: 0.7,
      bevelSize: 0.7,
      bevelSegments: 2,
    });
    hullGeo.rotateX(Math.PI / 2); // shape XY -> XZ, depth downwards (-Y)
    const hullMat = new THREE.MeshStandardMaterial({ color: 0x1e2c38, roughness: 0.58, metalness: 0.32 });
    const hull = new THREE.Mesh(hullGeo, hullMat);
    hull.position.y = -0.35;
    hull.castShadow = true;
    hull.receiveShadow = true;
    this.deckGroup.add(hull);

    // Boot-top orange/oxide waterline stripe
    const stripeGeo = new THREE.ExtrudeGeometry(hullShape, { depth: 1.3, bevelEnabled: false });
    stripeGeo.rotateX(Math.PI / 2);
    const stripeMat = new THREE.MeshStandardMaterial({ color: 0xa83b24, roughness: 0.65, metalness: 0.15 });
    const stripe = new THREE.Mesh(stripeGeo, stripeMat);
    stripe.scale.set(1.006, 1, 1.006);
    stripe.position.y = -3.6;
    this.deckGroup.add(stripe);

    // 3b. Deck surface with catch markings at z = 0
    const deckTex = makeDeckTexture();
    const deckGeo = new THREE.BoxGeometry(34, 0.4, 30);
    const deckMat = new THREE.MeshStandardMaterial({
      map: deckTex,
      roughness: 0.84,
      metalness: 0.18,
    });
    const deckPad = new THREE.Mesh(deckGeo, deckMat);
    deckPad.position.set(-4, -0.1, 0);
    deckPad.receiveShadow = true;
    this.deckGroup.add(deckPad);

    // Gunwale safety coaming along deck edge
    const coamMat = new THREE.MeshStandardMaterial({ color: 0xd98a26, roughness: 0.55, metalness: 0.25 });
    const sideCoamGeo = new THREE.BoxGeometry(58, 0.75, 0.45);
    for (const zSide of [-15.2, 15.2]) {
      const c = new THREE.Mesh(sideCoamGeo, coamMat);
      c.position.set(-6, 0.35, zSide);
      c.castShadow = true;
      this.deckGroup.add(c);
    }

    // 3c. Bridge & Superstructure forward (+x = +27..+37 m, well clear of booster)
    const bridgeGroup = new THREE.Group();
    bridgeGroup.position.set(30, 0, 0);
    const superMat = new THREE.MeshStandardMaterial({ color: 0xd8dfe6, roughness: 0.52, metalness: 0.18 });
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0x102838,
      roughness: 0.08,
      metalness: 0.85,
      envMapIntensity: 1.6,
    });
    const darkMetal = new THREE.MeshStandardMaterial({ color: 0x364450, roughness: 0.55, metalness: 0.5 });

    const lowerHouse = new THREE.Mesh(new THREE.BoxGeometry(9.5, 6.2, 18), superMat);
    lowerHouse.position.y = 3.1;
    lowerHouse.castShadow = true;
    lowerHouse.receiveShadow = true;
    bridgeGroup.add(lowerHouse);

    const upperDeck = new THREE.Mesh(new THREE.BoxGeometry(7.2, 4.2, 14), superMat);
    upperDeck.position.set(0.4, 8.3, 0);
    upperDeck.castShadow = true;
    bridgeGroup.add(upperDeck);

    const bridgeCab = new THREE.Mesh(new THREE.BoxGeometry(6.2, 3.0, 20), superMat);
    bridgeCab.position.set(-0.2, 11.8, 0);
    bridgeCab.castShadow = true;
    bridgeGroup.add(bridgeCab);

    const bridgeWin = new THREE.Mesh(new THREE.BoxGeometry(6.4, 1.4, 19.2), glassMat);
    bridgeWin.position.set(-0.3, 12.1, 0);
    bridgeGroup.add(bridgeWin);

    // Radar mast & communications domes
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.45, 7.5, 10), darkMetal);
    mast.position.set(0.5, 17.0, 0);
    mast.castShadow = true;
    bridgeGroup.add(mast);

    const radarBar = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.35, 3.8), superMat);
    radarBar.position.set(0.5, 20.6, 0);
    bridgeGroup.add(radarBar);

    for (const zOff of [-3.2, 3.2]) {
      const dome = new THREE.Mesh(new THREE.SphereGeometry(0.95, 14, 12), superMat);
      dome.position.set(0.8, 14.1, zOff);
      bridgeGroup.add(dome);
    }

    // Aft equipment containers (port/starboard edges)
    const contMat = new THREE.MeshStandardMaterial({ color: 0xc45a28, roughness: 0.65, metalness: 0.25 });
    for (const zOff of [-12.2, 12.2]) {
      const box = new THREE.Mesh(new THREE.BoxGeometry(8, 2.8, 3.0), contMat);
      box.position.set(-28, 1.4, zOff);
      box.castShadow = true;
      box.receiveShadow = true;
      this.deckGroup.add(box);
    }
    this.deckGroup.add(bridgeGroup);

    // 3d. Four Steel Lattice Catch Towers at corners (±12, ±12) using InstancedMesh
    const steelMat = new THREE.MeshStandardMaterial({
      color: 0x6c7c89,
      roughness: 0.42,
      metalness: 0.72,
    });
    const corners = [
      [M, M],
      [-M, M],
      [-M, -M],
      [M, -M],
    ];
    const towerHalf = 1.15;
    const bays = 9;
    const bayH = planeH / bays;

    // Collect transform matrices for legs, girts, and diagonal X-braces across all 4 towers
    const matrices = [];
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const addStrut = (a, b, r) => {
      const dir = new THREE.Vector3().subVectors(b, a);
      const len = dir.length();
      const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
      dummy.position.copy(mid);
      dummy.quaternion.setFromUnitVectors(up, dir.normalize());
      dummy.scale.set(r, len, r);
      dummy.updateMatrix();
      matrices.push(dummy.matrix.clone());
    };

    for (const [cx, cy] of corners) {
      const base = toThreeVec([cx, cy, 0]);
      const legOffsets = [
        [-towerHalf, -towerHalf],
        [towerHalf, -towerHalf],
        [towerHalf, towerHalf],
        [-towerHalf, towerHalf],
      ];
      // 4 vertical corner legs per tower
      for (const [ox, oz] of legOffsets) {
        const p0 = new THREE.Vector3(base.x + ox, 0, base.z + oz);
        const p1 = new THREE.Vector3(base.x + ox, planeH + 2.0, base.z + oz);
        addStrut(p0, p1, 0.22);
      }
      // Horizontal girts + diagonal braces per bay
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
          addStrut(a1, b1, 0.13); // girt
          addStrut(b % 2 === 0 ? a0 : b0, b % 2 === 0 ? b1 : a1, 0.10); // diagonal brace
        }
      }
    }

    const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 8);
    const towerInst = new THREE.InstancedMesh(unitCyl, steelMat, matrices.length);
    towerInst.castShadow = true;
    towerInst.receiveShadow = true;
    matrices.forEach((m, i) => towerInst.setMatrixAt(i, m));
    towerInst.instanceMatrix.needsUpdate = true;
    this.deckGroup.add(towerInst);

    // Top perimeter gantry rails at plane_height (where motor carriages travel)
    const span = M * 2;
    const beamMat = new THREE.MeshStandardMaterial({ color: 0x4b5a66, roughness: 0.4, metalness: 0.78 });
    const railX = new THREE.BoxGeometry(span + 2.4, 0.95, 1.1);
    const railZ = new THREE.BoxGeometry(1.1, 0.95, span + 2.4);
    for (const r of [
      { geo: railX, p: [0, M, planeH] },
      { geo: railX, p: [0, -M, planeH] },
      { geo: railZ, p: [M, 0, planeH] },
      { geo: railZ, p: [-M, 0, planeH] },
    ]) {
      const m = new THREE.Mesh(r.geo, beamMat);
      toThreeVec(r.p, m.position);
      m.castShadow = true;
      m.receiveShadow = true;
      this.deckGroup.add(m);
    }

    // Tower top warning beacons
    const beaconGeo = new THREE.SphereGeometry(0.32, 10, 8);
    const beaconMat = new THREE.MeshBasicMaterial({ color: 0xff5a36 });
    for (const [cx, cy] of corners) {
      const b = new THREE.Mesh(beaconGeo, beaconMat);
      toThreeVec([cx, cy, planeH + 2.4], b.position);
      this.deckGroup.add(b);
    }
  }

  _buildCablesAndCarriages() {
    const M = this.g.travel_max;
    const span = M * 2;
    const cableTex = makeCableTexture();

    this.cableMeshes = [];
    this.cableMats = [];
    this.carriageGroups = []; // [cableIdx][0 or 1]

    const carriageBodyGeo = new THREE.BoxGeometry(1.5, 1.25, 1.5);
    const winchGeo = new THREE.CylinderGeometry(0.45, 0.45, 1.0, 12);
    const carriageMat = new THREE.MeshStandardMaterial({ color: 0xe07b28, roughness: 0.45, metalness: 0.45 });
    const winchMat = new THREE.MeshStandardMaterial({ color: 0x26323c, roughness: 0.4, metalness: 0.8 });

    for (let i = 0; i < 4; i++) {
      const isX = i < 2; // +x, -x cables span along physics y (Three Z)
      const geo = new THREE.CylinderGeometry(0.20, 0.20, span, 14);
      if (isX) {
        geo.rotateX(Math.PI / 2);
      } else {
        geo.rotateZ(Math.PI / 2);
      }

      const mat = new THREE.MeshStandardMaterial({
        map: cableTex,
        color: 0xc2ccd4,
        roughness: 0.35,
        metalness: 0.85,
        emissive: 0x000000,
        emissiveIntensity: 0.45,
      });
      const cableMesh = new THREE.Mesh(geo, mat);
      cableMesh.castShadow = true;
      this.deckGroup.add(cableMesh);
      this.cableMeshes.push(cableMesh);
      this.cableMats.push(mat);

      // Two visible rail carriages on opposite gantry beams for each cable
      const pair = [];
      for (const side of [-1, 1]) {
        const cg = new THREE.Group();
        const body = new THREE.Mesh(carriageBodyGeo, carriageMat);
        body.castShadow = true;
        cg.add(body);

        const drum = new THREE.Mesh(winchGeo, winchMat);
        drum.position.y = 0.65;
        if (isX) drum.rotation.z = Math.PI / 2;
        else drum.rotation.x = Math.PI / 2;
        cg.add(drum);

        cg.userData.side = side;
        cg.userData.isX = isX;
        this.deckGroup.add(cg);
        pair.push(cg);
      }
      this.carriageGroups.push(pair);
    }
  }

  _buildBooster() {
    const { radius, length, com_height, hook_height, hook_tip_radius } = this.g;
    const hullTex = makeBoosterTexture();

    // Main cylindrical fuselage
    const hullGeo = new THREE.CylinderGeometry(radius, radius, length, 32);
    const hullMat = new THREE.MeshStandardMaterial({
      map: hullTex,
      roughness: 0.42,
      metalness: 0.35,
      envMapIntensity: 1.0,
    });
    const hull = new THREE.Mesh(hullGeo, hullMat);
    hull.position.y = length / 2 - com_height;
    hull.castShadow = true;
    hull.receiveShadow = true;
    this.boosterGroup.add(hull);

    // Rounded aerodynamic nose / forward dome
    const capGeo = new THREE.SphereGeometry(radius, 24, 12, 0, Math.PI * 2, 0, Math.PI * 0.5);
    const capMat = new THREE.MeshStandardMaterial({ color: 0x222c34, roughness: 0.45, metalness: 0.45 });
    const cap = new THREE.Mesh(capGeo, capMat);
    cap.scale.set(1, 0.55, 1);
    cap.position.y = length - com_height;
    cap.castShadow = true;
    this.boosterGroup.add(cap);

    // 4 Titanium Grid Fins near top (at 45 deg offsets so they sit cleanly between the 4 hooks)
    const finMat = new THREE.MeshStandardMaterial({ color: 0x4b5862, roughness: 0.38, metalness: 0.78 });
    const finY = length - com_height - 3.6;
    const finBoxGeo = new THREE.BoxGeometry(2.3, 0.28, 1.8);
    const finRimGeo = new THREE.BoxGeometry(2.4, 0.4, 0.18);
    for (let k = 0; k < 4; k++) {
      const angle = Math.PI / 4 + (k * Math.PI) / 2;
      const finHolder = new THREE.Group();
      finHolder.position.y = finY;
      finHolder.rotation.y = angle;

      const pad = new THREE.Mesh(finBoxGeo, finMat);
      pad.position.set(radius + 1.15, 0, 0);
      pad.castShadow = true;
      finHolder.add(pad);

      for (const zOff of [-0.85, 0, 0.85]) {
        const rib = new THREE.Mesh(finRimGeo, finMat);
        rib.position.set(radius + 1.15, 0, zOff);
        finHolder.add(rib);
      }
      this.boosterGroup.add(finHolder);
    }

    // 4 Clear Catch Hooks at hook_height - com_height along +x, -x, +y, -y
    this.hookMats = [];
    const hookY = hook_height - com_height;
    const armLen = hook_tip_radius - radius + 0.35;
    const armCenter = (radius + hook_tip_radius) / 2 - 0.12;

    for (let i = 0; i < 4; i++) {
      const [nx, ny] = OUTWARD[i];
      const hg = new THREE.Group();
      const mat = new THREE.MeshStandardMaterial({
        color: 0x3ec6f0,
        roughness: 0.3,
        metalness: 0.65,
        emissive: 0x000000,
        emissiveIntensity: 0.35,
      });
      this.hookMats.push(mat);

      const isX = Math.abs(nx) > 0.5;
      const armGeo = isX
        ? new THREE.BoxGeometry(armLen, 0.62, 0.55)
        : new THREE.BoxGeometry(0.55, 0.62, armLen);
      const arm = new THREE.Mesh(armGeo, mat);
      toThreeVec([nx * armCenter, ny * armCenter, hookY], arm.position);
      arm.castShadow = true;
      hg.add(arm);

      // Diagonal underside support gusset
      const gussetGeo = isX
        ? new THREE.BoxGeometry(armLen * 0.72, 0.38, 0.42)
        : new THREE.BoxGeometry(0.42, 0.38, armLen * 0.72);
      const gusset = new THREE.Mesh(gussetGeo, mat);
      toThreeVec([nx * (radius + 0.45), ny * (radius + 0.45), hookY - 0.58], gusset.position);
      if (isX) gusset.rotation.z = nx * 0.55;
      else gusset.rotation.x = ny * 0.55;
      hg.add(gusset);

      // Upturned tip stop at hook_tip_radius
      const tipGeo = new THREE.BoxGeometry(0.28, 0.9, 0.55);
      const tip = new THREE.Mesh(tipGeo, mat);
      if (!isX) tip.rotation.y = Math.PI / 2;
      toThreeVec([nx * hook_tip_radius, ny * hook_tip_radius, hookY + 0.35], tip.position);
      hg.add(tip);

      this.boosterGroup.add(hg);
    }

    // 4 Stowed lower aero strakes / landing leg fairings
    const legMat = new THREE.MeshStandardMaterial({ color: 0x1b2126, roughness: 0.65, metalness: 0.3 });
    const legGeo = new THREE.BoxGeometry(0.45, 7.2, 0.85);
    for (let k = 0; k < 4; k++) {
      const a = Math.PI / 4 + (k * Math.PI) / 2;
      const leg = new THREE.Mesh(legGeo, legMat);
      leg.position.set(Math.cos(a) * (radius + 0.1), -com_height + 4.0, Math.sin(a) * (radius + 0.1));
      leg.rotation.y = -a;
      leg.castShadow = true;
      this.boosterGroup.add(leg);
    }

    // 9 Sculpted Engine Nozzles (1 center + 8 outer ring) at base (-com_height)
    const bellPts = [
      new THREE.Vector2(0.18, 0.0),
      new THREE.Vector2(0.32, -0.35),
      new THREE.Vector2(0.44, -0.95),
      new THREE.Vector2(0.48, -1.25),
    ];
    const bellGeo = new THREE.LatheGeometry(bellPts, 14);
    const bellMat = new THREE.MeshStandardMaterial({
      color: 0x2b3036,
      roughness: 0.32,
      metalness: 0.88,
      side: THREE.DoubleSide,
    });
    const baseY = -com_height;
    const centerBell = new THREE.Mesh(bellGeo, bellMat);
    centerBell.position.y = baseY;
    this.boosterGroup.add(centerBell);
    for (let k = 0; k < 8; k++) {
      const a = (k * Math.PI) / 4;
      const bell = new THREE.Mesh(bellGeo, bellMat);
      bell.position.set(Math.cos(a) * 1.45, baseY, Math.sin(a) * 1.45);
      this.boosterGroup.add(bell);
    }
  }

  _buildFlameAndParticles() {
    const baseY = -this.g.com_height - 1.1;

    // 6a. Layered engine flame (inner white-hot core + outer amber shock plume)
    this.flameGroup = new THREE.Group();
    this.flameGroup.position.y = baseY;

    const coreGeo = new THREE.ConeGeometry(1.15, 7.5, 18, 1, true);
    coreGeo.rotateX(Math.PI);
    coreGeo.translate(0, -3.75, 0);
    this.coreMat = new THREE.MeshBasicMaterial({
      color: 0xfff5d6,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.flameCore = new THREE.Mesh(coreGeo, this.coreMat);
    this.flameGroup.add(this.flameCore);

    const outerGeo = new THREE.ConeGeometry(2.1, 14.5, 20, 1, true);
    outerGeo.rotateX(Math.PI);
    outerGeo.translate(0, -7.25, 0);
    this.outerMat = new THREE.MeshBasicMaterial({
      color: 0xff7b1c,
      transparent: true,
      opacity: 0.58,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.flameOuter = new THREE.Mesh(outerGeo, this.outerMat);
    this.flameGroup.add(this.flameOuter);

    // Dynamic engine glow light
    this.engineLight = new THREE.PointLight(0xff8e36, 18, 70, 1.4);
    this.engineLight.position.set(0, -3.5, 0);
    this.flameGroup.add(this.engineLight);

    this.boosterGroup.add(this.flameGroup);

    // 6b. Pre-allocated particle pools (exhaust smoke + deck/ocean spray)
    const sprite = makeSoftSpriteTexture();
    this.smokePool = this._createParticlePool(110, sprite, 0xcfd6dc, 4.4, 0.34);
    this.sprayPool = this._createParticlePool(110, sprite, 0xe8f4fa, 5.2, 0.28);
    this.scene.add(this.smokePool.points);
    this.scene.add(this.sprayPool.points);
  }

  _createParticlePool(count, map, color, size, opacity) {
    const pos = new Float32Array(count * 3);
    const vel = new Float32Array(count * 3);
    const life = new Float32Array(count);
    for (let i = 0; i < count; i++) pos[i * 3 + 1] = -999;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.PointsMaterial({
      map,
      color,
      size,
      transparent: true,
      opacity,
      depthWrite: false,
      sizeAttenuation: true,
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

  setSeaPreset(name) {
    this.presetName = name;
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
    const preset = CAMERA_PRESETS[name] || CAMERA_PRESETS.follow;
    if (name === "follow") {
      this.camera.position.set(
        this.followTarget.x + preset.pos[0],
        this.followTarget.y + (preset.pos[1] - preset.target[1]),
        this.followTarget.z + preset.pos[2],
      );
      this.controls.target.copy(this.followTarget);
    } else {
      this.camera.position.set(...preset.pos);
      this.controls.target.set(...preset.target);
    }
    this.controls.update();
  }

  update(envState) {
    if (!envState) return;
    toThreeVec(envState.deckPos, this.deckGroup.position);
    toThreeQuat(envState.deckQuat, this.deckGroup.quaternion);

    const planeH = this.g.plane_height;
    const M = this.g.travel_max;
    const limitKn = this.g.load_limit / 1000;

    for (let i = 0; i < 4; i++) {
      const [nx, ny] = OUTWARD[i];
      const d = envState.cables[i];
      toThreeVec([nx * d, ny * d, planeH], this.cableMeshes[i].position);

      const pair = this.carriageGroups[i];
      for (const cg of pair) {
        const s = cg.userData.side;
        const px = cg.userData.isX ? nx * d : s * M;
        const py = cg.userData.isX ? s * M : ny * d;
        toThreeVec([px, py, planeH], cg.position);
      }

      const on = envState.engaged[i];
      const loadFrac = Math.min(1, envState.tensions[i] / limitKn);
      if (on) {
        this.cableMats[i].color.setHex(loadFrac > 0.8 ? 0xff7052 : 0x52e088);
        this.cableMats[i].emissive.setHex(loadFrac > 0.8 ? 0x551100 : 0x0b401e);
        this.hookMats[i].color.setHex(0x52e088);
        this.hookMats[i].emissive.setHex(0x0d4022);
      } else {
        this.cableMats[i].color.setHex(0xd2dbe2);
        this.cableMats[i].emissive.setHex(0x000000);
        this.hookMats[i].color.setHex(0x3ec6f0);
        this.hookMats[i].emissive.setHex(0x000000);
      }
    }

    toThreeVec(envState.pos, this.boosterGroup.position);
    toThreeQuat(envState.quat, this.boosterGroup.quaternion);

    const engineOn = Boolean(envState.engineOn);
    this.flameGroup.visible = engineOn;
    this.engineLight.intensity = engineOn ? 18 + Math.random() * 6 : 0;

    // Update follow target toward the booster hooks / catch plane intersection
    const hookWorldY = this.boosterGroup.position.y + (this.g.hook_height - this.g.com_height);
    const desiredY = THREE.MathUtils.lerp(planeH, Math.max(planeH - 2, hookWorldY), 0.45);
    this.latestDesiredTarget.set(
      this.boosterGroup.position.x * 0.65,
      desiredY,
      this.boosterGroup.position.z * 0.65,
    );
    if (envState.t === 0 && this.camMode === "follow") {
      this._tmpDelta.subVectors(this.latestDesiredTarget, this.followTarget);
      this.followTarget.copy(this.latestDesiredTarget);
      this.camera.position.add(this._tmpDelta);
      this.controls.target.add(this._tmpDelta);
    }
    this.latestEngineOn = engineOn;
    this.latestHookHeight = envState.hookHeight;
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.renderer.setSize(w, h, false);
    }
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(dt = 1 / 60, simRunning = true) {
    this.elapsedTime += dt;
    this.oceanUniforms.uTime.value = this.elapsedTime;

    if (this.flameGroup.visible) {
      const f1 = 0.88 + Math.random() * 0.25;
      const f2 = 0.92 + Math.random() * 0.2;
      this.flameCore.scale.set(f2, f1, f2);
      this.flameOuter.scale.set(f2, 0.9 + Math.random() * 0.28, f2);

      if (simRunning) {
        this.boosterGroup.updateMatrixWorld(true);
        const basePos = this._tmpBase.set(0, -this.g.com_height - 2.0, 0).applyMatrix4(this.boosterGroup.matrixWorld);
        for (let k = 0; k < 2; k++) {
          this._spawnParticle(
            this.smokePool,
            basePos.x + (Math.random() - 0.5) * 2.2,
            basePos.y - Math.random() * 2.5,
            basePos.z + (Math.random() - 0.5) * 2.2,
            (Math.random() - 0.5) * 4.5,
            -8 - Math.random() * 6,
            (Math.random() - 0.5) * 4.5,
            1.4 + Math.random() * 0.9,
          );
        }
        // Deck & water blast spray when booster plume approaches deck
        if (basePos.y < 36) {
          const deckY = Math.max(0.6, this.deckGroup.position.y + 0.5);
          for (let k = 0; k < 2; k++) {
            const ang = Math.random() * Math.PI * 2;
            const spd = 9 + Math.random() * 14;
            this._spawnParticle(
              this.sprayPool,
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

    this._stepParticles(this.smokePool, dt, 2.2);
    this._stepParticles(this.sprayPool, dt, -3.5);

    if (this.camMode === "follow" && this.latestDesiredTarget) {
      this.prevFollowTarget.copy(this.followTarget);
      const alpha = 1 - Math.exp(-4.5 * dt);
      this.followTarget.lerp(this.latestDesiredTarget, alpha);
      this._tmpDelta.subVectors(this.followTarget, this.prevFollowTarget);
      this.camera.position.add(this._tmpDelta);
      this.controls.target.add(this._tmpDelta);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
