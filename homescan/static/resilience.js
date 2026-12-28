// Scores from 0 to 100 for how well each heating system stands up to an outage, a jump in prices and a shortage.
// comparison/resilience.py explains the method and supplies the measurements.
export const SHOCKS = [['outage', 'Power outage'], ['prices', 'Price jump'], ['shortage', 'Shortage']];
// A store of fuel for this many midwinter days protects fully.
const ENOUGH_DAYS = 30;

// Scores one system.
//   heating: the comparison, with the current prices
//   generatorKw: electric power that the house can make by itself
//   largestJump: the largest rise in dollars of the yearly bill among all systems
function scoreSystem(system, heating, generatorKw, largestJump) {
  const powered = system.cold_night_kw > 0 ? Math.min(1, generatorKw / system.cold_night_kw) : 1;
  // A shortage is bridged by fuel at the house, or by a grid that can switch between sources.
  const isElectric = Object.keys(system.amounts.middle).every(fuel => fuel === 'electricity_kwh');
  const shortage = isElectric ? heating.source_variety : Math.min(1, system.stored_days / ENOUGH_DAYS);
  const scores = { outage: 100 * powered, prices: 100 * (1 - computeJump(system, heating) / largestJump), shortage: 100 * shortage };
  return { ...scores, total: (scores.outage + scores.prices + scores.shortage) / 3 };
}

// Computes how many dollars the yearly bill would rise if every price jumped as much as it ever did in a year.
export function computeJump(system, heating) {
  return Object.entries(system.amounts.middle).reduce((sum, [fuel, amount]) => sum + amount * heating.prices.dollars[fuel] * heating.shocks.rises[fuel], 0);
}

export function scoreSystems(systems, heating, generatorKw) {
  const largestJump = Math.max(...systems.map(system => computeJump(system, heating)), 1e-9);
  const scores = systems.map(system => scoreSystem(system, heating, generatorKw, largestJump));
  return scores.map((score, index) => ({ ...score, places: findPlaces(scores, index) }));
}

// Finds the best and the worst place that a system takes under any weights of the three shocks, in steps of a tenth.
function findPlaces(scores, index) {
  const places = [];
  for (let outage = 0; outage <= 10; outage++) {
    for (let prices = 0; prices + outage <= 10; prices++) {
      const weigh = score => outage * score.outage + prices * score.prices + (10 - outage - prices) * score.shortage;
      const own = weigh(scores[index]);
      places.push(1 + scores.filter(score => weigh(score) > own + 1e-6).length);
    }
  }
  return [Math.min(...places), Math.max(...places)];
}
