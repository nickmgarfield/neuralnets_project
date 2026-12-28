// The tab that compares heating systems by cost, greenhouse gases and resilience. Prices can be changed, and all follows.
import { SHOCKS, computeJump, scoreSystems } from 'resilience';

export const FUELS = [
  ['electricity_kwh', 'Electricity', 'kWh', .01],
  ['gas_therm', 'Natural gas', 'therm', .01],
  ['oil_gallon', 'Heating oil', 'gallon', .01],
  ['propane_gallon', 'Propane', 'gallon', .01],
  ['wood_cord', 'Firewood', 'cord', 5],
];
const PLURALS = { kWh: 'kWh', therm: 'therms', gallon: 'gallons', cord: 'cords' };

export const computeCost = (amounts, dollars) => Object.entries(amounts).reduce((sum, [fuel, amount]) => sum + amount * dollars[fuel], 0);

// Above inflation, the yearly return that the money for the equipment could have earned elsewhere.
const INTEREST = .03;
const LB_PER_TON = 2000;
const RANGE = ['low', 'middle', 'high'];

// Spreads a price evenly over the years that the equipment lasts, with interest.
export const spreadPrice = (price, years) => price * INTEREST / (1 - (1 + INTEREST) ** -years);

// Computes everything that is compared for each system.
//   options.quotes: the owner's own prices for the equipment, by system
//   options.current, options.needsReplacing: what heats the house now, and whether it has to be bought anew
//   options.power, options.wood: how electricity and wood are counted, 'new' or 'average' and a kind of wood
//   options.generatorKw: power that the house can make in an outage
export function evaluate(systems, heating, options = {}) {
  const { dollars } = heating.prices, { carbon } = heating;
  const factors = {
    ...carbon.fuels,
    ...(options.power === 'average' && { electricity_kwh: carbon.electricity_average }),
    ...(options.wood && { wood_cord: carbon.wood[options.wood] }),
  };
  const scores = scoreSystems(systems, heating, options.generatorKw ?? 0);
  return systems.map((system, index) => {
    const { installation } = system, quote = options.quotes?.[system.key];
    const isOwned = system.key === options.current && !options.needsReplacing;
    const price = name => isOwned ? 0 : quote ?? installation[name];
    const forRange = compute => Object.fromEntries(RANGE.map(name => [name, compute(name)]));
    const energy = forRange(name => computeCost(system.amounts[name], dollars));
    return {
      ...system, energy, isOwned,
      price: price('middle'),
      total: forRange(name => energy[name] + installation.service_per_year + spreadPrice(price(name), installation.life_years)),
      carbonTons: forRange(name => (computeCost(system.amounts[name], factors) + system.refrigerant_lb) / LB_PER_TON),
      resilience: scores[index],
      quality: system.good_install && [system.good_install, system.poor_install].map(amounts => computeCost(amounts, dollars)),
    };
  });
}

// Three figures at most, because the estimate deserves no more.
export function roundCost(value) {
  const step = value < 1000 ? 10 : value < 10000 ? 50 : 100;
  return Math.round(value / step) * step;
}
export const formatDollars = value => `$${roundCost(value).toLocaleString('en-US')}`;

export function describeAmounts(amounts) {
  return FUELS.filter(([fuel]) => amounts[fuel] > 0).sort((a, b) => (a[0] === 'electricity_kwh') - (b[0] === 'electricity_kwh')).map(([fuel, , unit]) => {
    const text = Number(amounts[fuel].toPrecision(2)).toLocaleString('en-US');
    return `${text} ${PLURALS[unit]}${fuel === 'electricity_kwh' ? ' of electricity' : fuel === 'oil_gallon' ? ' of oil' : fuel === 'propane_gallon' ? ' of propane' : fuel === 'gas_therm' ? ' of gas' : fuel === 'wood_cord' ? ' of wood' : ''}`;
  }).join(', ');
}

const $ = id => document.getElementById(id);
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const formatTons = value => value < 10 ? value.toFixed(1) : String(Math.round(value));
const nameList = names => names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;

// The ways to compare. Lower is better in all but the resilience.
const VIEWS = {
  energy: { get: system => system.energy, format: formatDollars, title: 'Cost of energy per year', lead: 'Lowest cost of energy', unit: ' a year', more: ['less', 'more'] },
  total: { get: system => system.total, format: formatDollars, title: 'All costs per year: energy, service and equipment', lead: 'Lowest cost with equipment', unit: ' a year', more: ['less', 'more'] },
  carbon: { get: system => system.carbonTons, format: formatTons, title: 'Greenhouse gases per year, in tons of CO₂e', lead: 'Least greenhouse gas', unit: ' tons a year', more: ['tons less', 'tons more'] },
  resilience: { get: system => ({ middle: system.resilience.total }), format: value => String(Math.round(value)), title: 'Resilience, from 0 to 100', lead: 'Most resilient', unit: ' of 100', isScore: true },
};

export function rankSystems(systems, view) {
  const { get, isScore } = VIEWS[view];
  return [...systems].sort((a, b) => (get(a).middle - get(b).middle) * (isScore ? -1 : 1));
}

// Says which system does best. A stove is left out, because it rarely heats a whole house.
export function summarize(systems, view) {
  const { get, format, lead, unit, isScore } = VIEWS[view];
  const [best, next] = rankSystems(systems, view).filter(system => system.key !== 'wood');
  const [first, second] = [get(best).middle, get(next).middle];
  if (isScore ? second > .9 * first : first > .9 * second) return `${lead}: ${best.name.toLowerCase()} and ${next.name.toLowerCase()} are close, at ${format(first)} and ${format(second)}${unit}`;
  return `${lead}: ${best.name.toLowerCase()}, about ${format(first)}${unit}`;
}

// Says how many years the savings need to pay for a system.
export function describePayback(system, now) {
  const saved = now.energy.middle + now.installation.service_per_year - system.energy.middle - system.installation.service_per_year;
  const price = system.price - now.price;
  if (price <= 0) return saved >= 0 ? 'Costs no more to buy, and saves from the start' : '';
  if (saved <= 0) return 'Never pays for itself';
  const years = price / saved, life = system.installation.life_years, shown = Math.max(1, Math.round(years));
  return years > life ? `Savings do not pay for it within the ${life} years it lasts` : `Pays for itself in about ${shown} ${shown === 1 ? 'year' : 'years'}`;
}

let entered = { address: null };
const reset = result => ({
  address: result.address, dollars: {}, quotes: {}, current: '', needsReplacing: false, hasGas: result.heating.gas_share >= .4,
  view: 'energy', power: 'new', wood: 'mixed', generatorKw: 0,
});

function drawGlance(systems, now) {
  const head = element('tr');
  for (const name of ['', 'Energy per year', 'To buy and install', 'All costs per year', 'CO₂e per year', 'Resilience']) head.append(element('th', name));
  $('cost-glance').replaceChildren(head, ...rankSystems(systems, 'total').map(system => {
    const row = element('tr', undefined, system === now ? 'now' : undefined), name = element('th', system.name);
    name.scope = 'row';
    row.append(name, ...[
      formatDollars(system.energy.middle), system.isOwned ? 'Yours' : formatDollars(system.price), formatDollars(system.total.middle),
      `${formatTons(system.carbonTons.middle)} tons`, `${Math.round(system.resilience.total)} of 100`,
    ].map(text => element('td', text)));
    return row;
  }));
}

function describeRow(system, view, heating) {
  if (view === 'total') {
    const { installation } = system;
    return `Energy ${formatDollars(system.energy.middle)}, service ${formatDollars(installation.service_per_year)}, ${system.isOwned ? 'equipment already there' : `equipment ${formatDollars(system.price)} over ${installation.life_years} years`}`;
  }
  if (view === 'resilience') {
    const [best, worst] = system.resilience.places;
    const kept = system.cold_night_kw === 0 ? 'Needs no electricity' : `Draws ${system.cold_night_kw < 1 ? 'less than 1' : Math.round(system.cold_night_kw)} kW on a very cold night`;
    const stored = system.stored_days >= 180 ? ', wood for the winter' : system.stored_days > 0 ? `, ${Math.round(system.stored_days)} midwinter days in full tanks` : '';
    return `${kept}${stored}. A price jump adds ${formatDollars(computeJump(system, heating))} a year. Place ${best === worst ? best : `${best} to ${worst}`}, depending on what matters to you.`;
  }
  const leaked = view === 'carbon' && system.refrigerant_lb ? `, and ${formatTons(system.refrigerant_lb / LB_PER_TON)} tons from leaking refrigerant` : '';
  return `${describeAmounts(system.amounts.middle)}${leaked} (${system.size})`;
}

function drawTrack(system, view, largest) {
  const track = element('div', undefined, 'cost-track');
  const position = value => `${100 * value / largest}%`;
  if (view === 'resilience') {
    track.classList.add('scores');
    track.append(...SHOCKS.map(([shock, name]) => {
      const line = element('div'), rail = element('i'), bar = element('b');
      bar.style.width = `${system.resilience[shock]}%`;
      rail.append(bar);
      line.append(element('span', name), rail, element('span', String(Math.round(system.resilience[shock]))));
      return line;
    }));
    return track;
  }
  const { low, middle, high } = VIEWS[view].get(system), bar = element('b'), range = element('i');
  bar.style.width = position(middle);
  range.style.left = position(low);
  range.style.width = position(high - low);
  track.append(bar, range);
  return track;
}

function createQuote(system, heating) {
  const label = element('label', 'Your price, after rebates, $', 'cost-quote'), input = element('input');
  Object.assign(input, { type: 'number', min: 0, max: 200000, step: 'any', value: entered.quotes[system.key] ?? '', placeholder: roundCost(system.installation.middle) });
  input.onchange = () => {
    if (!input.checkValidity()) return;
    if (input.value === '') delete entered.quotes[system.key];
    else entered.quotes[system.key] = Number(input.value);
    draw(heating);
  };
  label.append(input, element('small', `Likely ${formatDollars(system.installation.low)} to ${formatDollars(system.installation.high)}: ${system.installation.note}`));
  return label;
}

function drawRows(systems, now, heating) {
  const { view } = entered, { get, format, more } = VIEWS[view];
  const largest = Math.max(...systems.map(system => get(system).high ?? 100), 1e-9);
  $('cost-rows').replaceChildren(...rankSystems(systems, view).map(system => {
    const row = element('li', undefined, system === now ? 'cost-row now' : 'cost-row');
    const label = element('div'), figure = element('div', undefined, 'cost-figure'), value = get(system);
    label.append(element('strong', system.name), element('span', describeRow(system, view, heating)));
    if (view === 'total' && !system.isOwned) label.append(createQuote(system, heating));
    figure.append(element('strong', format(value.middle)));
    if (value.low !== undefined) figure.append(element('span', `${format(value.low)} to ${format(value.high)}`));
    if (system === now) figure.append(element('span', 'What you have now'));
    else if (now && more) {
      const difference = value.middle - get(now).middle;
      figure.append(element('span', `${format(Math.abs(difference))} ${more[difference < 0 ? 0 : 1]} than now`));
      if (view === 'total') figure.append(element('span', describePayback(system, now)));
    }
    row.append(label, drawTrack(system, view, largest), figure);
    return row;
  }));
}

function describeView(systems, heating) {
  const { carbon, shocks, hours_of_safety: safety } = heating, percent = share => `${Math.round(100 * share)}%`;
  if (entered.view === 'energy') {
    const spread = systems.filter(system => system.quality).map(system => `${system.name.toLowerCase()} ${formatDollars(system.quality[0])} to ${formatDollars(system.quality[1])}`);
    return [`Heat pumps differ most with the installation. In homes where they were measured, the middle half would give: ${spread.join(', ')}.`];
  }
  if (entered.view === 'total') return [
    'The price of the equipment is spread over the years it usually lasts, at 3% interest above inflation. It assumes that the house has what the system connects to: radiators for a boiler, ducts for a central heat pump, a flue for a stove. New ducts, a larger electrical service or removing an old tank cost extra.',
    `Prices are before rebates. The federal tax credit for heat pumps ended with 2025.${heating.state === 'ME' ? ' Efficiency Maine pays $2,000 to $6,000 toward a project with two indoor units, depending on income.' : ' Ask your state and your utility what they pay.'} Enter the price in your quote, and the comparison follows.`,
  ];
  if (entered.view === 'carbon') {
    const range = carbon.electricity_low === carbon.electricity_high ? '' : `, ${carbon.electricity_low.toFixed(2)} to ${carbon.electricity_high.toFixed(2)} in eight scenarios of the future grid`;
    return [
      entered.power === 'average'
        ? `Electricity counts as ${carbon.electricity_average.toFixed(2)} lb of CO₂e per kWh: the average of the region's power plants in 2023, smokestacks only.`
        : `Electricity counts as ${carbon.fuels.electricity_kwh.toFixed(2)} lb of CO₂e per kWh${range}. That is what a heater that stays for 15 years adds, including the power plants built because of it.`,
      'Fuels count from the well to the chimney, with the methane that leaks on the way. Refrigerant is what heat pumps lose over their lives. Making the equipment is left out.',
      {
        mixed: 'Wood is not carbon neutral. Burning it releases more CO₂ than oil does for the same heat, and the forest needs decades to take that back. This counts what is still in the air on average over 40 years, for wood from a mixed harvest: 77% of what leaves the chimney. Against oil such wood breaks even after 15 to 30 years, and against natural gas after 60 to 90.',
        leftover: 'Tops, branches and fallen trees would have rotted anyway, so burning them adds little in the long run: 25% of what leaves the chimney, on average over 40 years. It breaks even with oil in under 5 years and with natural gas in about 10.',
        chimney: 'This counts all CO₂ that leaves the chimney in the year of burning, as if the forest took nothing back.',
      }[entered.wood],
    ];
  }
  const hours = limit => safety[limit] >= 168 ? 'a week or more' : `about ${safety[limit]} hours`;
  const years = { electricity_kwh: 'electricity', gas_therm: 'gas', oil_gallon: 'oil', propane_gallon: 'propane' };
  const jumps = Object.entries(years).map(([fuel, name]) => `${name} ${percent(shocks.rises[fuel])} (${shocks.rise_years[fuel]})`);
  return [
    `Power outage: the share of a very cold night's heat that stays on. The average customer in this state is without power ${Math.round(shocks.outage_hours)} hours a year, and was for ${Math.round(shocks.worst_outage_hours)} in ${shocks.worst_outage_year}. If the heat fails in the coldest spell of a typical winter, this house falls below 50 °F after ${hours('50')} and below 40 °F after ${hours('40')}. Better insulation buys time with any system.`,
    `Price jump: the dollars that your bill would rise if prices jumped as much as in their worst year since 2000, compared with the worst system. Those jumps were ${nameList(jumps)}. Nobody records the price of wood, so it gets the median, ${percent(shocks.rises.wood_cord)}.`,
    `Shortage: how much of 30 midwinter days the fuel at the house covers. The grid stores nothing for you but has many sources, so electricity scores the chance that two kWh come from different ones, ${percent(heating.source_variety)}. Pipeline gas has neither, though it rarely fails: its shortages show up as price.`,
    'The total weighs all three equally. That is a choice, not a fact, so each row also says which places it takes under any other weights.',
  ];
}

function draw(heating) {
  const systems = evaluate(heating.systems.filter(system => system.key !== 'gas' || entered.hasGas), heating, entered);
  const now = systems.find(system => system.key === entered.current);
  drawGlance(systems, now);
  drawRows(systems, now, heating);
  $('cost-answer').textContent = summarize(systems, entered.view);
  $('cost-title').textContent = VIEWS[entered.view].title;
  $('cost-bars-note').hidden = entered.view === 'resilience';
  $('cost-explained').replaceChildren(...describeView(systems, heating).map(text => element('p', text)));
  for (const node of document.querySelectorAll('#cost-options [data-view]')) node.hidden = node.dataset.view !== entered.view;
  for (const button of document.querySelectorAll('#cost-views button')) button.setAttribute('aria-pressed', button.dataset.view === entered.view);
}

export function showCosts(result) {
  const { heating } = result;
  $('costs-missing').hidden = Boolean(heating);
  $('costs-content').hidden = !heating;
  if (!heating) return;
  if (entered.address !== result.address) entered = reset(result);
  Object.assign(heating.prices.dollars, entered.dollars);
  const redraw = () => draw(heating);

  const { low, middle, high } = heating.heat_btu, million = value => Math.round(value / 1e6);
  $('cost-heat').textContent = `In a typical year this house needs about ${million(middle)} million Btu of heat to stay at 68 °F, likely ${million(low)} to ${million(high)}. On a very cold night, ${Math.round(heating.design_temp_f)} °F, it needs ${(Math.round(heating.design_heat_btu_per_h / 1000) * 1000).toLocaleString('en-US')} Btu/h.`;
  const { areas, notes } = heating.prices;
  $('cost-prices').replaceChildren(...FUELS.map(([fuel, name, unit]) => {
    const label = element('label', `${name}, $ per ${unit}`), input = element('input');
    Object.assign(input, { type: 'number', min: 0, max: 5000, step: 'any', required: true, value: heating.prices.dollars[fuel] });
    input.oninput = () => {
      if (input.value === '' || !input.checkValidity()) return;
      entered.dollars[fuel] = heating.prices.dollars[fuel] = Number(input.value);
      redraw();
    };
    label.append(input);
    if (areas[fuel]) label.append(element('small', `Average for: ${areas[fuel]}`));
    return label;
  }));
  const isData = note => !note.startsWith('Created');
  $('cost-sources').replaceChildren(...[
    ...notes.filter(isData), 'wood: a usual price for a cord of seasoned hardwood in New England, not a survey.',
    ...heating.carbon.notes.filter(isData), ...heating.shocks.notes.filter(isData),
  ].map(note => element('li', note)));

  $('cost-gas').checked = entered.hasGas;
  $('cost-gas-share').textContent = `About ${Math.round(heating.gas_share * 100)}% of houses in this state heat with it.`;
  $('cost-gas').onchange = () => { entered.hasGas = $('cost-gas').checked; redraw(); };
  const current = $('cost-current'), replacing = $('cost-replacing');
  current.replaceChildren(new Option('Choose', ''), ...heating.systems.map(system => new Option(system.name, system.key)));
  current.value = entered.current;
  replacing.checked = entered.needsReplacing;
  replacing.parentElement.parentElement.hidden = !entered.current;
  current.onchange = () => {
    entered.current = current.value;
    replacing.parentElement.parentElement.hidden = !entered.current;
    if (current.value === 'gas') $('cost-gas').checked = entered.hasGas = true;
    redraw();
  };
  replacing.onchange = () => { entered.needsReplacing = replacing.checked; redraw(); };
  for (const [id, name] of [['cost-power', 'power'], ['cost-wood', 'wood']]) {
    $(id).value = entered[name];
    $(id).onchange = () => { entered[name] = $(id).value; redraw(); };
  }
  $('cost-generator').checked = entered.generatorKw > 0;
  $('cost-generator').onchange = () => { entered.generatorKw = $('cost-generator').checked ? heating.generator_kw : 0; redraw(); };
  $('cost-generator-kw').textContent = `${heating.generator_kw} kW`;
  for (const button of document.querySelectorAll('#cost-views button')) button.onclick = () => { entered.view = button.dataset.view; redraw(); };
  redraw();
}
