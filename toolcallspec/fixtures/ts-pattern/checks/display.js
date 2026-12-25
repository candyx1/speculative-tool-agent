const expected=["paid", "declined"]; const actual=[...document.querySelectorAll('#items li')].map(n=>n.textContent);
document.querySelector('#verification').textContent=(JSON.stringify(actual)===JSON.stringify(expected) && document.querySelector('#count').textContent===String(expected.length))?'DISPLAY_CONTRACT_OK':'DISPLAY_CONTRACT_FAILED';
