// Tests of the browser code that compares heating systems by cost, greenhouse gases and resilience.
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';

// The page finds its modules by name.
registerHooks({ resolve: (name, context, next) => next(name === 'resilience' ? new URL('../homescan/static/resilience.js', import.meta.url).href : name, context) });
const { describeAmounts, describePayback, evaluate, formatDollars, rankSystems, spreadPrice, summarize } = await import('../homescan/static/costs.js');

const system = (key, name, amounts, price, life, extra) => ({
  key, name, amounts: { low: amounts, middle: amounts, high: amounts }, refrigerant_lb: 0, stored_days: 0,
  installation: { low: price / 2, middle: price, high: 2 * price, service_per_year: 0, life_years: life }, ...extra,
});
const systems = [
  system('oil', 'Oil boiler', { electricity_kwh: 100, oil_gallon: 1000 }, 10000, 23, { cold_night_kw: .2, stored_days: 15 }),
  system('ductless', 'Ductless heat pumps', { electricity_kwh: 10000 }, 25000, 15, { cold_night_kw: 9, refrigerant_lb: 600 }),
  system('wood', 'Wood stove', { wood_cord: 7 }, 7000, 18, { cold_night_kw: 0, stored_days: 180 }),
];
const createHeating = changes => ({
  prices: { dollars: { electricity_kwh: .3, oil_gallon: 4.7, wood_cord: 350, ...changes } },
  carbon: { fuels: { electricity_kwh: .36, oil_gallon: 27, wood_cord: 3700 }, electricity_average: .54, wood: { mixed: 3700, leftover: 1300, chimney: 4700 } },
  shocks: { rises: { electricity_kwh: .3, oil_gallon: .6, wood_cord: .4 } },
  source_variety: .6,
});
const run = (options, changes) => evaluate(systems, createHeating(changes), options);
const find = (evaluated, key) => evaluated.find(item => item.key === key);
const order = (evaluated, view) => rankSystems(evaluated, view).map(item => item.key);

test('systems are ranked by cost, and a new price changes the order', () => {
  assert.deepEqual(order(run(), 'energy'), ['wood', 'ductless', 'oil']);
  assert.deepEqual(order(run({}, { oil_gallon: 2 }), 'energy'), ['oil', 'wood', 'ductless']);
});

test('the summary leaves out the stove and admits a near tie', () => {
  assert.equal(summarize(run(), 'energy'), 'Lowest cost of energy: ductless heat pumps, about $3,000 a year');
  assert.match(summarize(run({}, { oil_gallon: 3 }), 'energy'), /are close/);
});

test('amounts are rounded, with the fuel first', () => {
  assert.equal(describeAmounts({ electricity_kwh: 457, oil_gallon: 1001.6 }), '1,000 gallons of oil, 460 kWh of electricity');
  assert.equal(formatDollars(4833), '$4,850');
});

test('the price of equipment is paid back with interest', () => {
  const payment = spreadPrice(10000, 15);
  let debt = 10000;
  for (let year = 0; year < 15; year++) debt = debt * 1.03 - payment;
  assert.ok(Math.abs(debt) < 1e-6);
});

test('equipment in the house costs nothing until it needs replacing, and a quote replaces the guess', () => {
  assert.equal(find(run({ current: 'oil' }), 'oil').price, 0);
  assert.equal(find(run({ current: 'oil', needsReplacing: true }), 'oil').price, 10000);
  const quoted = find(run({ quotes: { ductless: 9000 } }), 'ductless');
  assert.equal(quoted.price, 9000);
  assert.equal(quoted.total.low, quoted.total.high);
});

test('savings pay for a system in time, too late or never', () => {
  const describe = (options, changes) => { const all = run({ current: 'oil', ...options }, changes); return describePayback(find(all, 'ductless'), find(all, 'oil')); };
  assert.equal(describe({}), 'Pays for itself in about 14 years');
  assert.match(describe({}, { oil_gallon: 4 }), /within the 15 years/);
  assert.equal(describe({}, { oil_gallon: 2 }), 'Never pays for itself');
  assert.match(describe({ needsReplacing: true, quotes: { ductless: 9000 } }), /from the start/);
});

test('greenhouse gases count refrigerant, the kind of wood and the kind of electricity', () => {
  const tons = (options, key) => find(run(options), key).carbonTons.middle;
  assert.equal(tons({}, 'ductless'), (3600 + 600) / 2000);
  assert.equal(tons({ power: 'average' }, 'ductless'), (5400 + 600) / 2000);
  assert.ok(tons({ wood: 'leftover' }, 'wood') < tons({}, 'wood') && tons({}, 'wood') < tons({ wood: 'chimney' }, 'wood'));
});

test('resilience follows from power, prices and stores', () => {
  const alone = run().map(item => item.resilience), backed = run({ generatorKw: 4.5 }).map(item => item.resilience);
  assert.deepEqual(alone.map(score => score.outage), [0, 0, 100]);
  assert.deepEqual(backed.map(score => score.outage), [100, 50, 100]);
  assert.equal(alone[0].prices, 0);
  assert.deepEqual(alone.map(score => score.shortage), [50, 60, 100]);
  // The stove leads in all but the price jump.
  assert.deepEqual(alone[2].places, [1, 2]);
  assert.deepEqual(backed[0].places, [1, 3]);
});
