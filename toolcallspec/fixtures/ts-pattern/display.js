const rows = window.REPORT;
const values = rows.map(value => ({paid:'paid',declined:'declined',unknown:'unknown'})[value]);
document.querySelector('#items').replaceChildren(...values.map(value => {
 const li=document.createElement('li'); li.textContent=value; return li;
}));
document.querySelector('#count').textContent=String(values.length);
