// node dashboard/test_model.js : the browser model must match PyTorch
const { ShotNet, winProb } = require('./model.js'), D = require('./data.json'), net = new ShotNet(D.lstm);
for (const k of D.lstm.checks) net.predict(k.seq, k.ctx).forEach((p, i) => { if (Math.abs(p - k.p[i]) > 1e-4) throw Error(`mismatch ${p} vs ${k.p[i]}`); });
const [a, b] = D.players, x = winProb(D.win, a, b, 0, 0, [3, 1]).p, y = winProb(D.win, b, a, 0, 0, [1, 3]).p;
if (Math.abs(x + y - 1) > 1e-9) throw Error('win probabilities do not add to 1');
console.log('ok', x.toFixed(3));
