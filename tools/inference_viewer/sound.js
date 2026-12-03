const sound = {
  volume: .2, scratch: .43, rumble: .13, speed: .8, brightness: .4, brightenOnSpeed: .55,
  resonance: .46, wander: .16, grainRate: 12, attack: 35, release: 85, tick: .17, liftTick: .08, pan: .55,
};

export function createWritingSound() {
  let audio, filter, friction, panner;
  let contact = false;

  function unlock() {
    if (!("AudioContext" in window)) return;
    try {
      if (!audio) {
        audio = new AudioContext();
        const source = audio.createBufferSource();
        const buffer = audio.createBuffer(1, audio.sampleRate * 2, audio.sampleRate);
        const samples = buffer.getChannelData(0);
        let low = 0;
        for (let i = 0; i < samples.length; i += 1) {
          const sample = Math.random() * 2 - 1;
          low = low * .87 + sample * .13;
          samples[i] = .27 * sample + low * .73;
        }
        source.buffer = buffer;
        source.loop = true;
        filter = audio.createBiquadFilter();
        filter.type = "bandpass";
        friction = audio.createGain();
        friction.gain.value = 0;
        panner = audio.createStereoPanner();
        source.connect(filter).connect(friction).connect(panner).connect(audio.destination);
        source.start();
      }
      if (audio.state === "suspended") audio.resume().catch(() => {});
    } catch {
      audio = null;
    }
  }

  function tick(volume, lift) {
    if (!volume) return;
    const at = audio.currentTime;
    const hit = audio.createOscillator();
    const gain = audio.createGain();
    hit.type = "triangle";
    hit.frequency.setValueAtTime((lift ? 680 : 570) * (.7 + sound.brightness), at);
    hit.frequency.exponentialRampToValueAtTime(lift ? 285 : 155, at + .038);
    gain.gain.setValueAtTime(volume * .16, at);
    gain.gain.exponentialRampToValueAtTime(.0001, at + .052);
    hit.connect(gain).connect(panner);
    hit.start();
    hit.stop(at + .056);
  }

  return {
    unlock,
    update(pose, width) {
      if (audio?.state !== "running") return;
      const next = pose.type === "ink";
      const at = audio.currentTime;
      const grain = Math.sin(at * sound.grainRate * Math.PI * 2) * sound.wander;
      const intensity = (.3 + sound.speed * .45 + grain * .28) * sound.scratch;
      if (next !== contact) tick((next ? sound.tick : sound.liftTick) * sound.volume, !next);
      friction.gain.setTargetAtTime(next ? sound.volume * (intensity + .27 * sound.rumble) : 0,
        at, (next ? sound.attack : sound.release) / 1000);
      filter.frequency.setTargetAtTime(110 + 1850 * sound.brightness + 920 * sound.brightenOnSpeed * sound.speed -
        100 * sound.rumble + grain * 180, at, .06);
      filter.Q.setTargetAtTime(.25 + 2 * sound.resonance, at, .1);
      const pan = Math.max(-1, Math.min(1, pose.point[0] / width * 2 - 1)) * sound.pan;
      panner.pan.setTargetAtTime(pan, at, .07);
      contact = next;
    },
  };
}
