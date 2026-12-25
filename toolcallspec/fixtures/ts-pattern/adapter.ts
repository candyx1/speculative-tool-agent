import {match, P} from './projects/ts-pattern/src/index';
const cfg = require('./settings.json');
export function evaluate() {
 const rows = [{type:'paid',amount:7},{type:'paid',amount:'bad'},{type:'declined',reason:'expired'}];
 return {classes: rows.map(row => match(row)
  .with({type:'paid',amount:P.number}, () => 'paid')
  .with({type:'declined'}, () => cfg.declined)
  .otherwise(() => 'unknown'))};
}
