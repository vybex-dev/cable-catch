// Procedural Web Audio API synthesizer: engine, wind, waves, cable motors, and hook clank.

export class SoundEngine {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this.master = null;
    this.started = false;
    this.prevEngaged = [false, false, false, false];
  }

  unlock(onReady = null) {
    if (this.started) {
      if (this.ctx && this.ctx.state === "suspended") {
        this.ctx.resume().then(() => { if (onReady) onReady(); }).catch(() => {});
      }
      return this.ctx?.state === "running";
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;

    this.ctx = new AudioCtx();
    this.master = this.ctx.createGain();
    this.master.gain.value = this.muted ? 0 : 0.45;
    this.master.connect(this.ctx.destination);

    // 2-second looping noise buffer shared by engine, wind, waves, and clank transients
    const sampleRate = this.ctx.sampleRate;
    const len = sampleRate * 2;
    this.noiseBuf = this.ctx.createBuffer(1, len, sampleRate);
    const data = this.noiseBuf.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < len; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.997 * b0 + white * 0.029;
      b1 = 0.985 * b1 + white * 0.032;
      b2 = 0.950 * b2 + white * 0.048;
      data[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + white * 0.18) * 1.4));
    }

    const makeLoopNoise = (filterType, freq, q = 1) => {
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuf;
      src.loop = true;
      const filter = this.ctx.createBiquadFilter();
      filter.type = filterType;
      filter.frequency.value = freq;
      filter.Q.value = q;
      const gain = this.ctx.createGain();
      gain.gain.value = 0;
      src.connect(filter);
      filter.connect(gain);
      gain.connect(this.master);
      src.start();
      return { filter, gain };
    };

    // 1. Engine rumble + low tone
    this.engineNoise = makeLoopNoise("lowpass", 210, 0.9);
    this.engineSub = this.ctx.createOscillator();
    this.engineSub.type = "sawtooth";
    this.engineSub.frequency.value = 52;
    const subFilter = this.ctx.createBiquadFilter();
    subFilter.type = "lowpass";
    subFilter.frequency.value = 130;
    this.engineSubGain = this.ctx.createGain();
    this.engineSubGain.gain.value = 0;
    this.engineSub.connect(subFilter);
    subFilter.connect(this.engineSubGain);
    this.engineSubGain.connect(this.master);
    this.engineSub.start();

    // 2. Wind rush
    this.wind = makeLoopNoise("bandpass", 580, 1.4);

    // 3. Ocean waves (slowly modulated surf)
    this.waves = makeLoopNoise("lowpass", 310, 0.7);
    const waveLfo = this.ctx.createOscillator();
    waveLfo.frequency.value = 0.16;
    const waveLfoGain = this.ctx.createGain();
    waveLfoGain.gain.value = 110;
    waveLfo.connect(waveLfoGain);
    waveLfoGain.connect(this.waves.filter.frequency);
    waveLfo.start();

    // 4. Cable winch motors
    this.motorOsc = this.ctx.createOscillator();
    this.motorOsc.type = "triangle";
    this.motorOsc.frequency.value = 160;
    const motorFilter = this.ctx.createBiquadFilter();
    motorFilter.type = "bandpass";
    motorFilter.frequency.value = 260;
    motorFilter.Q.value = 1.5;
    this.motorGain = this.ctx.createGain();
    this.motorGain.gain.value = 0;
    this.motorOsc.connect(motorFilter);
    motorFilter.connect(this.motorGain);
    this.motorGain.connect(this.master);
    this.motorOsc.start();

    this.started = true;
    if (this.ctx.state === "suspended") {
      this.ctx.resume().then(() => { if (onReady) onReady(); }).catch(() => {});
    } else if (onReady) {
      onReady();
    }
    return this.ctx.state === "running";
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    if (this.master && this.ctx) {
      this.master.gain.setTargetAtTime(this.muted ? 0 : 0.45, this.ctx.currentTime, 0.03);
    }
  }

  resetScenario() {
    this.prevEngaged = [false, false, false, false];
    this.crashPlayed = false;
  }

  playCrash() {
    if (!this.started || !this.ctx || this.muted) return;
    const now = this.ctx.currentTime;
    const boom = this.ctx.createBufferSource();
    boom.buffer = this.noiseBuf;
    const lp = this.ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.setValueAtTime(650, now);
    lp.frequency.exponentialRampToValueAtTime(95, now + 0.9);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.65, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 1.0);
    boom.connect(lp);
    lp.connect(g);
    g.connect(this.master);
    boom.start(now);
    boom.stop(now + 1.05);
  }

  playClank(impactSpeed = 2.0) {
    if (!this.started || !this.ctx || this.muted) return;
    const now = this.ctx.currentTime;
    const strength = Math.max(0.35, Math.min(1.0, impactSpeed / 3.0));

    // Metallic steel clank partials
    for (const [freq, amp, decay] of [
      [390, 0.24 * strength, 0.22],
      [740, 0.16 * strength, 0.17],
      [1290, 0.10 * strength, 0.11],
    ]) {
      const osc = this.ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.88, now + decay);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(amp, now);
      g.gain.exponentialRampToValueAtTime(0.0005, now + decay);
      osc.connect(g);
      g.connect(this.master);
      osc.start(now);
      osc.stop(now + decay + 0.02);
    }

    // Brief mechanical snap transient
    const snap = this.ctx.createBufferSource();
    snap.buffer = this.noiseBuf;
    const bp = this.ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.value = 1800;
    bp.Q.value = 1.2;
    const sg = this.ctx.createGain();
    sg.gain.setValueAtTime(0.32 * strength, now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
    snap.connect(bp);
    bp.connect(sg);
    sg.connect(this.master);
    snap.start(now);
    snap.stop(now + 0.07);
  }

  update(env, { playing, heave = 0, windSpeed = 0 } = {}) {
    if (!this.started || !this.ctx || !env) return;
    const now = this.ctx.currentTime;
    const active = Boolean(playing && env.outcome === 0);

    // Engine sound when firing
    const eng = active && env.engineOn;
    const proximity = Math.max(0, Math.min(1, 1 - Math.max(0, env.hookHeight) / 60));
    const engLevel = eng ? 0.24 + 0.22 * proximity : 0;
    this.engineNoise.gain.gain.setTargetAtTime(engLevel, now, 0.05);
    this.engineNoise.filter.frequency.setTargetAtTime(175 + 140 * proximity, now, 0.06);
    this.engineSubGain.gain.setTargetAtTime(eng ? 0.07 + 0.05 * proximity : 0, now, 0.05);

    // Wind & ocean surf
    const windNorm = Math.min(1, Math.max(0, windSpeed) / 22);
    this.wind.gain.gain.setTargetAtTime(active ? windNorm * 0.14 : windNorm * 0.04, now, 0.12);
    this.wind.filter.frequency.setTargetAtTime(420 + windNorm * 620, now, 0.12);

    const waveNorm = Math.min(1, Math.max(0.08, heave / 2.0));
    this.waves.gain.gain.setTargetAtTime(0.03 + waveNorm * 0.14, now, 0.15);

    // Cable motor whine proportional to active cable speed
    const meanCableSpd = env.cableVel
      ? env.cableVel.reduce((acc, v) => acc + Math.abs(v), 0) / 4
      : 0;
    const motorLevel = active ? Math.min(0.08, (meanCableSpd / 3.0) * 0.08) : 0;
    this.motorGain.gain.setTargetAtTime(motorLevel, now, 0.04);
    this.motorOsc.frequency.setTargetAtTime(140 + meanCableSpd * 48, now, 0.04);

    // Hook engagement clanks & crash boom
    if (env.outcome > 1 && !this.crashPlayed) {
      this.crashPlayed = true;
      this.playCrash();
    }
    if (env.engaged) {
      for (let i = 0; i < 4; i++) {
        if (env.engaged[i] && !this.prevEngaged[i]) {
          this.playClank(Math.abs(env.vel?.[2] ?? 2.0));
        }
        this.prevEngaged[i] = Boolean(env.engaged[i]);
      }
    }
  }
}
