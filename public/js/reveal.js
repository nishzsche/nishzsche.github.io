/*
 * On the home page the experiments' drawings are printed in purple. The pointer opens a round window
 * onto the real colours: an untinted copy of the drawing, clipped to a circle by main.css (.art-real).
 */
(function () {
  document.querySelectorAll('.experiments .art').forEach(function (art) {
    var card = art.parentNode;   // the card's link covers the drawing, so listen on the card
    var tinted = art.querySelector('img');
    var real;

    function follow(e) {
      var box = art.getBoundingClientRect();
      var x = e.clientX - box.left, y = e.clientY - box.top;
      var over = x >= 0 && y >= 0 && x <= box.width && y <= box.height;
      if (over && !real) {
        real = tinted.cloneNode();
        real.className = 'art-real';
        real.loading = 'eager';
        art.appendChild(real);
      }
      if (over) {
        art.style.setProperty('--x', x + 'px');
        art.style.setProperty('--y', y + 'px');
      }
      art.classList.toggle('open', over);
    }

    function leave() { art.classList.remove('open'); }

    card.addEventListener('pointerdown', follow);
    card.addEventListener('pointermove', follow);
    ['pointerleave', 'pointercancel'].forEach(function (name) { card.addEventListener(name, leave); });
  });
})();
