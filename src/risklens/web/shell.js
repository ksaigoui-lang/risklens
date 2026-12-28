/* RiskLens Unified Sidebar Shell (Linear-inspired, zero frameworks, 390px mobile safe).
 *
 * Mounts `.rl-main-content` FIRST in DOM and fixed `.rl-sidebar` / `.rl-mobile-bar`
 * AFTER it using non-colliding <div> semantics with ARIA roles so legacy pages using
 * bare tag selectors (`nav`, `header`, `aside`, `button`) keep working identically.
 */
(function () {
  "use strict";

  if (window.__risklensShellMounted) return;
  window.__risklensShellMounted = true;

  const NAV_ITEMS = [
    { key: "dashboard", href: "/", label: "概要", shortLabel: "概要", icon: "grid" },
    { key: "shock", href: "/shock", label: "ショック", shortLabel: "ショック", icon: "bolt" },
    { key: "charts", href: "/charts", label: "チャート", shortLabel: "チャート", icon: "line" },
    { key: "portfolio", href: "/portfolio", label: "仮想ポートフォリオ", shortLabel: "仮想PF", icon: "sub", sub: true },
    { key: "optimization", href: "/optimization", label: "最適化", shortLabel: "最適化", icon: "sliders" },
    { key: "compare", href: "/compare", label: "比較", shortLabel: "比較", icon: "layers" },
  ];

  const ICONS = {
    grid: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="5" height="5" rx="1.2"/><rect x="9" y="2" width="5" height="5" rx="1.2"/><rect x="2" y="9" width="5" height="5" rx="1.2"/><rect x="9" y="9" width="5" height="5" rx="1.2"/></svg>',
    bolt: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 1.5L3.5 9h4l-.5 5.5L12.5 7h-4L9 1.5z"/></svg>',
    line: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12.5h12"/><path d="M2.5 10l3.2-3.5 3 2.2 4.8-5.2"/></svg>',
    sub: '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 3v6h8"/><path d="M9.5 6.5L12 9l-2.5 2.5"/></svg>',
    sliders: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="4" cy="11.5" r="1.5"/><circle cx="8" cy="7.5" r="1.5"/><circle cx="12" cy="4.5" r="1.5"/><path d="M3 13c2-4.5 5-7.5 10-9"/></svg>',
    layers: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2L2 5.5 8 9l6-3.5L8 2z"/><path d="M2 8.5L8 12l6-3.5"/><path d="M2 11.5L8 15l6-3.5"/></svg>',
  };

  function detectActiveNav() {
    const attr = document.body && document.body.getAttribute("data-rl-nav");
    if (attr) return attr;
    const meta = document.querySelector('meta[name="rl-nav"]');
    if (meta && meta.content) return meta.content;
    const p = window.location.pathname;
    if (p === "/shock") return "shock";
    if (p === "/charts") return "charts";
    if (p === "/portfolio") return "portfolio";
    if (p === "/optimization") return "optimization";
    if (p === "/compare") return "compare";
    return "dashboard";
  }

  function injectShellStyles() {
    if (document.getElementById("rlShellStyles")) return;
    const style = document.createElement("style");
    style.id = "rlShellStyles";
    style.textContent = [
      "body.rl-has-shell{margin:0 !important;padding:0 !important;max-width:none !important;background:#faf9fd !important;overflow-x:hidden !important;}",
      ".rl-main-content{margin-left:228px;min-height:100vh;width:calc(100% - 228px);max-width:100%;}",
      ".rl-main-inner{max-width:1080px;margin:0 auto;padding:32px 32px 68px;}",
      "body[data-rl-page='dashboard'] .rl-main-inner{padding:0;max-width:none;}",
      ".rl-sidebar{position:fixed;top:0;left:0;bottom:0;width:228px;background:#f7f6fb;border-right:1px solid #ece9f5;display:flex;flex-direction:column;z-index:900;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Hiragino Sans','Yu Gothic',sans-serif;}",
      ".rl-sidebar-head{display:flex;align-items:center;justify-content:space-between;padding:20px 18px 14px;border-bottom:1px solid #efecf7;}",
      ".rl-brand{display:inline-flex;align-items:center;gap:9px;text-decoration:none;color:#1c1b22;font-weight:600;font-size:0.94rem;letter-spacing:-0.015em;min-height:44px;}",
      ".rl-brand-mark-box{width:22px;height:22px;border-radius:7px;background:linear-gradient(135deg,#6d5ce7,#9a8cf2);display:inline-flex;align-items:center;justify-content:center;color:#fff;font-size:0.72rem;font-weight:700;flex-shrink:0;}",
      ".rl-env-pill{font-size:0.66rem;font-weight:500;color:#76738c;background:#ffffff;border:1px solid #e7e3f3;border-radius:999px;padding:2px 7px;font-variant-numeric:tabular-nums;}",
      ".rl-sidebar-mode{padding:14px 16px 6px;}",
      ".rl-shell-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:0.72rem;font-weight:600;background:#f2effe;color:#4f3ec2;border:1px solid #ddd6fa;max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}",
      ".rl-shell-badge::before{content:'';width:6px;height:6px;border-radius:50%;background:#6d5ce7;flex-shrink:0;}",
      ".rl-shell-badge.is-market{background:#f5f3ff;color:#5b21b6;border-color:#c4b5fd;}",
      ".rl-shell-badge.is-market::before{background:#7c3aed;}",
      ".rl-shell-badge.is-local{background:#ffffff;color:#1e293b;border-color:#cbd5e1;}",
      ".rl-shell-badge.is-local::before{background:#1e293b;}",
      ".rl-nav-list{display:flex;flex-direction:column;gap:2px;padding:8px 12px;flex:1;overflow-y:auto;}",
      ".rl-nav-link{display:flex;align-items:center;gap:10px;min-height:44px;padding:0 12px;border-radius:10px;text-decoration:none;color:#5d5a72;font-size:0.84rem;font-weight:500;border:1px solid transparent;transition:background 0.12s ease,color 0.12s ease;}",
      ".rl-nav-link:hover{background:#efecf8;color:#1c1b22;}",
      ".rl-nav-link.is-sub{padding-left:28px;font-size:0.78rem;min-height:44px;color:#76738c;}",
      ".rl-nav-link.is-active{background:#ffffff;color:#4f3ec2;font-weight:600;border-color:#e5dff8;box-shadow:0 1px 2px rgba(28,27,34,0.03);}",
      ".rl-nav-link.is-active svg{color:#6d5ce7;}",
      ".rl-sidebar-foot{padding:14px 18px 18px;border-top:1px solid #efecf7;font-size:0.7rem;color:#76738c;line-height:1.5;}",
      ".rl-mobile-bar{display:none;position:fixed;top:0;left:0;right:0;height:56px;background:rgba(255,255,255,0.96);backdrop-filter:blur(8px);border-bottom:1px solid #ece9f5;z-index:920;padding:0 12px;align-items:center;justify-content:space-between;gap:8px;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Hiragino Sans','Yu Gothic',sans-serif;}",
      ".rl-menu-toggle{display:inline-flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:10px;border:1px solid #ece9f5;background:#ffffff;color:#1c1b22;cursor:pointer;flex-shrink:0;user-select:none;}",
      ".rl-menu-toggle:hover{background:#f5f3fa;border-color:#ddd6fa;}",
      ".rl-mobile-title{display:inline-flex;align-items:center;gap:7px;text-decoration:none;color:#1c1b22;font-weight:600;font-size:0.92rem;min-height:44px;}",
      ".rl-backdrop{position:fixed;inset:0;background:rgba(28,27,34,0.32);z-index:890;}",
      ".rl-backdrop[hidden]{display:none;}",
      "@media (max-width: 860px){",
      "  .rl-mobile-bar{display:flex;}",
      "  .rl-main-content{margin-left:0;width:100%;padding-top:56px;}",
      "  .rl-main-inner{padding:16px 14px 48px;}",
      "  body[data-rl-page='dashboard'] .rl-main-inner{padding:0;}",
      "  .rl-sidebar{transform:translateX(-104%);transition:transform 0.2s ease;box-shadow:0 12px 32px rgba(28,27,34,0.14);z-index:940;width:264px;max-width:84vw;}",
      "  .rl-sidebar.is-open{transform:translateX(0);}",
      "}",
    ].join("\n");
    document.head.appendChild(style);
  }

  function updateShellModeBadges(mode, label) {
    const badges = [
      document.getElementById("rlShellModeBadge"),
      document.getElementById("rlShellModeBadgeMobile"),
    ].filter(Boolean);
    badges.forEach((node) => {
      node.textContent = label;
      node.className = "rl-shell-badge" + (mode ? " is-" + mode : "");
    });
  }

  function inferPageMode() {
    const active = detectActiveNav();
    if (active === "shock") {
      const banner = document.getElementById("modeBanner");
      if (banner && banner.classList.contains("is-local")) {
        updateShellModeBadges("local", "実保有");
      } else {
        updateShellModeBadges("demo", "合成デモ");
      }
      return;
    }
    if (active === "optimization") {
      const modeSel = document.getElementById("mode");
      if (modeSel && modeSel.value === "market") {
        updateShellModeBadges("market", "実価格");
      } else {
        updateShellModeBadges("demo", "合成デモ");
      }
      return;
    }
    if (active === "portfolio") {
      const sel = document.querySelector("select");
      if (sel && sel.value === "market") {
        updateShellModeBadges("market", "実価格");
      } else {
        updateShellModeBadges("demo", "合成デモ");
      }
      return;
    }
    if (active === "charts") {
      const inp = document.querySelector("form input");
      const val = inp ? inp.value.trim().toUpperCase() : "DEMO";
      if (val && val !== "DEMO") {
        updateShellModeBadges("market", "実価格");
      } else {
        updateShellModeBadges("demo", "合成デモ");
      }
      return;
    }
    if (active === "compare") {
      const out = document.querySelector("output");
      if (out && out.textContent.indexOf("実価格") !== -1) {
        updateShellModeBadges("market", "実価格");
      } else {
        updateShellModeBadges("demo", "合成デモ");
      }
    }
  }

  function mountShell() {
    if (!document.body) return;
    injectShellStyles();

    const activeNav = detectActiveNav();
    document.body.setAttribute("data-rl-nav", activeNav);
    document.body.classList.add("rl-has-shell");

    // 1. Wrap existing non-script body children into .rl-main-content FIRST in DOM
    const mainWrap = document.createElement("div");
    mainWrap.className = "rl-main-content";
    mainWrap.id = "rlMainContent";

    const innerWrap = document.createElement("div");
    innerWrap.className = "rl-main-inner";

    const nodesToMove = [];
    Array.from(document.body.childNodes).forEach((node) => {
      if (node.nodeType === 1 && node.tagName === "SCRIPT") return;
      nodesToMove.push(node);
    });
    nodesToMove.forEach((node) => innerWrap.appendChild(node));
    mainWrap.appendChild(innerWrap);
    document.body.insertBefore(mainWrap, document.body.firstChild);

    // 2. Backdrop + Fixed Linear Sidebar + Mobile Top Bar (placed AFTER main content)
    const backdrop = document.createElement("div");
    backdrop.className = "rl-backdrop";
    backdrop.id = "rlBackdrop";
    backdrop.hidden = true;

    const sidebar = document.createElement("div");
    sidebar.className = "rl-sidebar";
    sidebar.id = "rlSidebar";
    sidebar.setAttribute("role", "complementary");
    sidebar.setAttribute("aria-label", "RiskLens ナビゲーション");

    const navHtml = NAV_ITEMS.map((item) => {
      const isActive = item.key === activeNav;
      const cls = "rl-nav-link" + (item.sub ? " is-sub" : "") + (isActive ? " is-active" : "");
      return (
        '<a class="' + cls + '" href="' + item.href + '" data-rl-link="' + item.key + '"' +
        (isActive ? ' aria-current="page"' : "") + ">" +
        (ICONS[item.icon] || "") +
        "<span>" + item.label + "</span></a>"
      );
    }).join("");

    sidebar.innerHTML =
      '<div class="rl-sidebar-head">' +
        '<a href="/" class="rl-brand"><span class="rl-brand-mark-box" aria-hidden="true">R</span><span>RiskLens</span></a>' +
        '<span class="rl-env-pill">LOCAL</span>' +
      "</div>" +
      '<div class="rl-sidebar-mode">' +
        '<span class="rl-shell-badge" id="rlShellModeBadge">合成デモ</span>' +
      "</div>" +
      '<div class="rl-nav-list" role="navigation" aria-label="画面切替">' +
        navHtml +
      "</div>" +
      '<div class="rl-sidebar-foot">' +
        "ループバック限定（127.0.0.1）<br>過去データと前提条件のみ表示" +
      "</div>";

    const mobileBar = document.createElement("div");
    mobileBar.className = "rl-mobile-bar";
    mobileBar.innerHTML =
      '<div class="rl-menu-toggle" id="rlMenuToggle" role="button" tabindex="0" aria-label="ナビゲーションを開く" aria-expanded="false" aria-controls="rlSidebar">' +
        '<svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M3 5h14M3 10h14M3 15h14"/></svg>' +
      "</div>" +
      '<a href="/" class="rl-mobile-title"><span class="rl-brand-mark-box" aria-hidden="true">R</span><span>RiskLens</span></a>' +
      '<span class="rl-shell-badge" id="rlShellModeBadgeMobile">合成デモ</span>';

    document.body.appendChild(backdrop);
    document.body.appendChild(sidebar);
    document.body.appendChild(mobileBar);

    const toggleEl = document.getElementById("rlMenuToggle");

    function setOpen(open) {
      sidebar.classList.toggle("is-open", open);
      backdrop.hidden = !open;
      if (toggleEl) {
        toggleEl.setAttribute("aria-expanded", open ? "true" : "false");
        toggleEl.setAttribute("aria-label", open ? "ナビゲーションを閉じる" : "ナビゲーションを開く");
      }
    }

    if (toggleEl) {
      toggleEl.addEventListener("click", () => setOpen(!sidebar.classList.contains("is-open")));
      toggleEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          setOpen(!sidebar.classList.contains("is-open"));
        }
      });
    }
    backdrop.addEventListener("click", () => setOpen(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setOpen(false);
    });

    // Listen for mode changes from Dashboard or sub-pages
    document.addEventListener("risklens:mode", (ev) => {
      if (ev && ev.detail && ev.detail.mode_badge) {
        updateShellModeBadges(ev.detail.view_mode || "demo", ev.detail.mode_badge);
      }
    });

    // Observe mode changes on legacy sub-screens cleanly
    const modeObsTarget = document.getElementById("modeBanner") || document.querySelector("output");
    if (modeObsTarget && typeof MutationObserver !== "undefined") {
      new MutationObserver(() => inferPageMode()).observe(modeObsTarget, {
        attributes: true,
        childList: true,
        subtree: true,
        characterData: true,
      });
    }
    document.addEventListener("change", () => setTimeout(inferPageMode, 50));
    inferPageMode();

    // Redraw canvases cleanly after sidebar changes main viewport width
    setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountShell);
  } else {
    mountShell();
  }
})();
