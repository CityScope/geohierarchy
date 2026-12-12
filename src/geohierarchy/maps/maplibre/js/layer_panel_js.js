// The legend panel's two arrows and the page's own buttons in the map's control group.
//   __layerPanel('controls')  folds the layer controls away and keeps the legend (and back)
//   __layerPanel('legend')    hides the legend too, a map icon stays to bring it back (and back)
// Pages built before the arrows existed get them here, and the dark-mode button moves into the group of the zoom buttons and the compass, where the 3D button is.
(function() {
  if (window.__layerPanel) return;
  window.__layerPanel = function(which) {
    var wrap = document.getElementById('layer-switcher'), body = document.getElementById('layer-switcher-body');
    var ctl = document.getElementById('layer-controls-toggle'), tog = document.getElementById('layer-switcher-toggle');
    if (!wrap || !body || !ctl || !tog) return;
    if (which === 'controls') {
      var off = body.classList.toggle('collapsed');
      ctl.innerHTML = off ? '&#9662;' : '&#9652;'; ctl.title = off ? 'Show the controls' : 'Hide the controls (keep the legend)';
    } else {
      var hide = !wrap.classList.contains('legend-collapsed');
      wrap.classList.toggle('legend-collapsed', hide);
      if (hide) { wrap.dataset.bodyWas = body.classList.contains('collapsed') ? '1' : '0'; body.classList.add('collapsed'); tog.innerHTML = '&#x1F5FA;&#xFE0F;'; tog.title = 'Show the legend'; }
      else { if (wrap.dataset.bodyWas !== '1') body.classList.remove('collapsed'); tog.innerHTML = '&#10005;'; tog.title = 'Hide the legend'; }
    }
  };
  function ensureArrows() {
    var head = document.getElementById('layer-switcher-head'), old = document.getElementById('layer-switcher-toggle');
    if (!head || !old || document.getElementById('layer-controls-toggle')) return;
    var st = document.createElement('style');
    st.textContent = '#layer-controls-toggle{border:1px solid #ccc;background:#f4f4f4;border-radius:3px;font:11px sans-serif;padding:2px 6px;cursor:pointer}#layer-switcher.legend-collapsed #layer-controls-toggle{display:none}';
    document.head.appendChild(st);
    var ctl = document.createElement('button'); ctl.id = 'layer-controls-toggle'; ctl.type = 'button'; ctl.title = 'Hide the controls (keep the legend)'; ctl.innerHTML = '&#9652;';
    ctl.onclick = function() { window.__layerPanel('controls'); };
    old.onclick = function() { window.__layerPanel('legend'); };
    old.innerHTML = '&#10005;'; old.title = 'Hide the legend';
    old.parentNode.insertBefore(ctl, old);
  }
  function moveDark() {
    var b = document.getElementById('mapDarkBtn'), g = document.querySelector('.maplibregl-ctrl-top-left .maplibregl-ctrl-group');
    if (!b || !g || b.parentNode === g) return;
    b.classList.remove('pill', 'fab'); b.classList.add('navbtn');
    b.style.cssText = 'display:block;border:0;border-top:1px solid #ddd;border-radius:0;background:transparent;width:29px;height:29px;margin:0;padding:0;font-size:15px;line-height:29px;text-align:center;cursor:pointer;';
    g.appendChild(b);
  }
  var n = 0, t = setInterval(function() { ensureArrows(); moveDark(); if (++n > 80) clearInterval(t); }, 500);
})();
