const fs = require("fs"); require("../play/engine.js");
const ref = JSON.parse(fs.readFileSync(__dirname + "/../play/ref.json"));
const CM = require("../play/chess.min.js"); const Chess = CM.Chess || CM;
for (const name of ["phase4", "released"]) {
  const man = JSON.parse(fs.readFileSync(`${__dirname}/../play/${name}.json`));
  const buf = fs.readFileSync(`${__dirname}/../play/${name}.bin`);
  const m = new Pawn.Model(man, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
  let maxd = 0, agree = 0, vd = 0; const t0 = Date.now();
  ref.fens.forEach((fen, n) => {
    const e = Pawn.encode(fen), r = m.forward(e.board, e.castle, e.ep), R = ref[name].pol[n];
    const g = new Chess(fen), legal = g.moves({ verbose: true }).filter(x => !x.promotion || x.promotion === "q");
    let bj = -1, br = -1, sj = -Infinity, sr = -Infinity;
    for (const mv of legal) { const i = Pawn.moveIndex(mv.from, mv.to, e.flip);
      maxd = Math.max(maxd, Math.abs(r.pol[i] - R[i]));
      if (r.pol[i] > sj) { sj = r.pol[i]; bj = i; } if (R[i] > sr) { sr = R[i]; br = i; } }
    agree += bj === br; vd = Math.max(vd, Math.abs(r.value - ref[name].val[n]));
  });
  console.log(name, "max legal-logit diff", maxd.toFixed(4), "value diff", vd.toFixed(4), "best move agree", agree + "/" + ref.fens.length, ((Date.now() - t0) / ref.fens.length).toFixed(0) + " ms/pos");
}
