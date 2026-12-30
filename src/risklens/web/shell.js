/* RiskLens Unified Sidebar Shell
 * - Text-only brand name `RiskLens` (NO brand icon, per owner instruction)
 * - Grouped light sidebar on seamless `#f6f5fa` canvas with pure-white active item card
 * - Uniform 16x16 / 1.5px stroke nav icons; indented sub-item for 仮想ポートフォリオ
 * - Distinct mode icons + text labels (never color-only state indicators)
 * - Mounts `.rl-main-content` FIRST in DOM so legacy bare-tag selectors stay intact.
 */
(function () {
  "use strict";

  if (window.__risklensShellMounted) return;
  window.__risklensShellMounted = true;

  const NAV_GROUPS = [
    {
      label: null,
      items: [
        { key: "dashboard", href: "/", label: "Overview", icon: "grid" },
      ],
    },
    {
      label: "Analytics",
      items: [
        { key: "shock", href: "/shock", label: "Shock", icon: "bolt" },
        { key: "charts", href: "/charts", label: "Charts", icon: "line" },
        { key: "portfolio", href: "/portfolio", label: "Portfolio", icon: null, sub: true },
        { key: "optimization", href: "/optimization", label: "Optimization", icon: "sliders" },
        { key: "compare", href: "/compare", label: "Compare", icon: "layers" },
      ],
    },
  ];

  /* All navigation icons strictly 16x16, stroke-width 1.5 */
  const ICONS = {
    grid: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/></svg>',
    bolt: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 1.5L3.5 9h4l-.5 5.5L12.5 7h-4L9 1.5z"/></svg>',
    line: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12.5h12"/><path d="M2.5 10l3.2-3.5 3 2.2 4.8-5.2"/></svg>',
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
      "body.rl-has-shell{margin:0 !important;padding:16px !important;max-width:none !important;background:#e4e7ef !important;overflow-x:hidden !important;}",
      ".rl-app-frame{max-width:1320px;margin:0 auto;min-height:calc(100vh - 32px);background:#f3f4f8;border:1px solid #d9dde8;border-radius:20px;box-shadow:0 1px 2px rgba(24,23,31,0.04);display:flex;align-items:stretch;overflow:hidden;}",
      ".rl-main-content{order:2;flex:1;min-width:0;min-height:100%;}",
      ".rl-main-inner{max-width:1120px;margin:0 auto;padding:24px 32px 48px;}",
      "body[data-rl-page='dashboard'] .rl-main-inner{padding:0;max-width:none;}",
      "body[data-rl-page='dashboard'] .rl-sidebar-mode{display:none;}",
      "body[data-rl-page='dashboard'].rl-has-shell{background:#020302 !important;color:#f3f6f4 !important;}",
      "body[data-rl-page='dashboard'] .rl-app-frame{background:#070908;border-color:#1b211d;box-shadow:0 1px 2px rgba(0,0,0,0.45);}",
      "body[data-rl-page='dashboard'] .rl-sidebar{background:#070908;border-right-color:#161b17;}",
      "body[data-rl-page='dashboard'] .rl-sidebar-head{margin:16px 12px 8px;padding:8px 12px;background:#0d100e;border:1px solid #1c221e;border-radius:12px;}",
      "body[data-rl-page='dashboard'] .rl-brand{color:#f3f6f4;min-height:36px;}",
      "body[data-rl-page='dashboard'] .rl-env-tag{color:#6f7872;font-size:11px;}",
      "body[data-rl-page='dashboard'] .rl-nav-group-label{color:#5e6661;}",
      "body[data-rl-page='dashboard'] .rl-nav-link{color:#8c958f;}",
      "body[data-rl-page='dashboard'] .rl-nav-link svg{color:#77807a;}",
      "body[data-rl-page='dashboard'] .rl-nav-link:hover{background:#121613;color:#f3f6f4;}",
      "body[data-rl-page='dashboard'] .rl-nav-link.is-sub{color:#7c857f;border-left-color:#1e2520;}",
      "body[data-rl-page='dashboard'] .rl-nav-link.is-active{background:#161c18;color:#f3f6f4;border-color:#263029;box-shadow:0 1px 2px rgba(0,0,0,0.35);}",
      "body[data-rl-page='dashboard'] .rl-nav-link.is-sub.is-active{border-left:2px solid #2ec976;color:#2ec976;}",
      "body[data-rl-page='dashboard'] .rl-nav-link.is-active svg{color:#2ec976;}",
      "body[data-rl-page='dashboard'] .rl-sidebar-foot{margin:12px;padding:12px;background:#0d100e;border:1px solid #1c221e;border-radius:12px;color:#78817b;}",
      "body[data-rl-page='dashboard'] .rl-mobile-bar{background:#070908;border-bottom-color:#181e1a;}",
      "body[data-rl-page='dashboard'] .rl-menu-toggle{background:#0f1310;border-color:#1f2621;color:#f3f6f4;}",
      "body[data-rl-page='dashboard'] .rl-mobile-title{color:#f3f6f4;}",
      "body[data-rl-page='dashboard'] .rl-shell-badge{background:#112319;color:#2ec976;border-color:#1f402e;}",
      ".rl-sidebar{order:1;position:relative;width:216px;flex-shrink:0;background:#f3f4f8;border-right:1px solid #e6e8f0;display:flex;flex-direction:column;z-index:900;font-family:'SF Pro Display','Helvetica Neue',-apple-system,BlinkMacSystemFont,'Hiragino Sans',sans-serif;letter-spacing:-0.01em;}",
      ".rl-sidebar-head{display:flex;align-items:center;justify-content:space-between;padding:16px 16px 8px;}",
      ".rl-brand{display:inline-flex;align-items:center;text-decoration:none;color:#111318;font-weight:500;font-size:18px;letter-spacing:-0.025em;min-height:44px;}",
      ".rl-env-tag{font-size:12px;font-weight:400;color:#5f5c73;font-variant-numeric:tabular-nums;}",
      ".rl-sidebar-mode{padding:0 16px 16px;}",
      ".rl-shell-badge{display:inline-flex;align-items:center;padding:4px 8px;border-radius:6px;font-size:12px;font-weight:500;background:#f2effe;color:#4b3ab8;border:1px solid #dad2f8;max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}",
      ".rl-shell-badge.is-market{background:#f2effe;color:#4b3ab8;border-color:#dad2f8;}",
      ".rl-shell-badge.is-local{background:#ffffff;color:#111318;border-color:#d8d5e3;}",
      ".rl-nav-list{display:flex;flex-direction:column;gap:4px;padding:0 16px 16px;flex:1;overflow-y:auto;}",
      ".rl-nav-group-label{font-size:12px;font-weight:500;text-transform:uppercase;color:#85889c;padding:16px 8px 8px;letter-spacing:0.06em;}",
      ".rl-nav-link{display:flex;align-items:center;gap:8px;min-height:44px;padding:0 8px;border-radius:8px;text-decoration:none;color:#4a4d60;font-size:14px;font-weight:400;border:1px solid transparent;transition:background 0.12s ease,color 0.12s ease;}",
      ".rl-nav-link svg{flex-shrink:0;color:#66697d;}",
      ".rl-nav-link:hover{background:#e9ebf2;color:#111318;}",
      ".rl-nav-link.is-sub{margin-left:16px;padding-left:8px;font-size:12px;min-height:44px;color:#5f6275;border-left:1px solid #d9dce8;border-radius:0 8px 8px 0;}",
      ".rl-nav-link.is-active{background:#ffffff;color:#4b3ab8;font-weight:500;border-color:#e6e8f0;box-shadow:0 1px 2px rgba(24,23,31,0.04);}",
      ".rl-nav-link.is-sub.is-active{border-left:2px solid #6d5ce7;color:#4b3ab8;}",
      ".rl-nav-link.is-active svg{color:#6d5ce7;}",
      ".rl-sidebar-foot{padding:16px;border-top:1px solid #e6e8f0;font-size:12px;color:#5f6275;line-height:1.5;}",
      ".rl-mobile-bar{display:none;position:fixed;top:0;left:0;right:0;height:56px;background:#ffffff;border-bottom:1px solid #e6e8f0;z-index:920;padding:0 16px;align-items:center;justify-content:space-between;gap:8px;font-family:'SF Pro Display','Helvetica Neue',-apple-system,BlinkMacSystemFont,'Hiragino Sans',sans-serif;letter-spacing:-0.01em;}",
      ".rl-menu-toggle{display:inline-flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:8px;border:1px solid #e6e8f0;background:#ffffff;color:#111318;cursor:pointer;flex-shrink:0;user-select:none;}",
      ".rl-menu-toggle:hover{background:#f3f4f8;border-color:#dad2f8;}",
      ".rl-mobile-title{display:inline-flex;align-items:center;text-decoration:none;color:#111318;font-weight:600;font-size:18px;letter-spacing:-0.025em;min-height:44px;}",
      ".rl-backdrop{position:fixed;inset:0;background:rgba(17,19,24,0.28);z-index:890;}",
      ".rl-backdrop[hidden]{display:none;}",
      "@media (max-width: 860px){",
      "  body.rl-has-shell{padding:0 !important;background:#f3f4f8 !important;}",
      "  .rl-app-frame{max-width:none;min-height:100vh;border:none;border-radius:0;box-shadow:none;display:block;overflow:visible;}",
      "  .rl-mobile-bar{display:flex;}",
      "  .rl-main-content{width:100%;padding-top:56px;}",
      "  .rl-main-inner{padding:16px 16px 32px;}",
      "  body[data-rl-page='dashboard'] .rl-main-inner{padding:0;}",
      "  .rl-sidebar{position:fixed;top:0;left:0;bottom:0;transform:translateX(-104%);transition:transform 0.2s ease;box-shadow:0 1px 2px rgba(24,23,31,0.04);z-index:940;width:256px;max-width:84vw;}",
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
        updateShellModeBadges("local", "Local holdings");
      } else {
        updateShellModeBadges("demo", "Synthetic demo");
      }
      return;
    }
    if (active === "optimization") {
      const modeSel = document.getElementById("mode");
      if (modeSel && modeSel.value === "market") {
        updateShellModeBadges("market", "Live prices");
      } else {
        updateShellModeBadges("demo", "Synthetic demo");
      }
      return;
    }
    if (active === "portfolio") {
      const sel = document.querySelector("select");
      if (sel && sel.value === "market") {
        updateShellModeBadges("market", "Live prices");
      } else {
        updateShellModeBadges("demo", "Synthetic demo");
      }
      return;
    }
    if (active === "charts") {
      const inp = document.querySelector("form input");
      const val = inp ? inp.value.trim().toUpperCase() : "DEMO";
      if (val && val !== "DEMO") {
        updateShellModeBadges("market", "Live prices");
      } else {
        updateShellModeBadges("demo", "Synthetic demo");
      }
      return;
    }
    if (active === "compare") {
      const out = document.querySelector("output");
      if (out && out.textContent.indexOf("実価格") !== -1) {
        updateShellModeBadges("market", "Live prices");
      } else {
        updateShellModeBadges("demo", "Synthetic demo");
      }
    }
  }

  function mountShell() {
    if (!document.body) return;
    injectShellStyles();

    const activeNav = detectActiveNav();
    document.body.setAttribute("data-rl-nav", activeNav);
    document.body.classList.add("rl-has-shell");

    // 1. Wrap existing non-script body children into .rl-app-frame > .rl-main-content FIRST in DOM
    const appFrame = document.createElement("div");
    appFrame.className = "rl-app-frame";
    appFrame.id = "rlAppFrame";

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
    appFrame.appendChild(mainWrap);
    document.body.insertBefore(appFrame, document.body.firstChild);

    // 2. Backdrop + Fixed Grouped Sidebar + Mobile Top Bar (placed AFTER main content)
    const backdrop = document.createElement("div");
    backdrop.className = "rl-backdrop";
    backdrop.id = "rlBackdrop";
    backdrop.hidden = true;

    const sidebar = document.createElement("div");
    sidebar.className = "rl-sidebar";
    sidebar.id = "rlSidebar";
    sidebar.setAttribute("role", "complementary");
    sidebar.setAttribute("aria-label", "RiskLens ナビゲーション");

    const navHtml = NAV_GROUPS.map((group) => {
      const head = group.label
        ? '<div class="rl-nav-group-label">' + group.label + "</div>"
        : "";
      const links = group.items.map((item) => {
        const isActive = item.key === activeNav;
        const cls = "rl-nav-link" + (item.sub ? " is-sub" : "") + (isActive ? " is-active" : "");
        return (
          '<a class="' + cls + '" href="' + item.href + '" data-rl-link="' + item.key + '"' +
          (isActive ? ' aria-current="page"' : "") + ">" +
          (item.icon ? ICONS[item.icon] : "") +
          "<span>" + item.label + "</span></a>"
        );
      }).join("");
      return head + links;
    }).join("");

    sidebar.innerHTML =
      '<div class="rl-sidebar-head">' +
        '<a href="/" class="rl-brand">RiskLens</a>' +
        '<span class="rl-env-tag">LOCAL</span>' +
      "</div>" +
      '<div class="rl-sidebar-mode">' +
        '<span class="rl-shell-badge" id="rlShellModeBadge">Synthetic demo</span>' +
      "</div>" +
      '<div class="rl-nav-list" role="navigation" aria-label="Navigation">' +
        navHtml +
      "</div>" +
      '<div class="rl-sidebar-foot">' +
        "127.0.0.1 · Local<br>過去データに基づく分析であり、将来の成果を保証しません" +
      "</div>";

    const mobileBar = document.createElement("div");
    mobileBar.className = "rl-mobile-bar";
    mobileBar.innerHTML =
      '<div class="rl-menu-toggle" id="rlMenuToggle" role="button" tabindex="0" aria-label="Menu" aria-expanded="false" aria-controls="rlSidebar">' +
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><path d="M2 4h12M2 8h12M2 12h12"/></svg>' +
      "</div>" +
      '<a href="/" class="rl-mobile-title">RiskLens</a>' +
      '<span class="rl-shell-badge" id="rlShellModeBadgeMobile">Synthetic demo</span>';

    appFrame.appendChild(sidebar);
    document.body.appendChild(backdrop);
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

    document.addEventListener("risklens:mode", (ev) => {
      if (ev && ev.detail && ev.detail.mode_badge) {
        updateShellModeBadges(ev.detail.view_mode || "demo", ev.detail.mode_badge);
      }
    });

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

    setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountShell);
  } else {
    mountShell();
  }
})();
