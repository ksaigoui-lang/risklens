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
        { key: "dashboard", href: "/", label: "概要", icon: "grid" },
      ],
    },
    {
      label: "分析",
      items: [
        { key: "shock", href: "/shock", label: "ショック", icon: "bolt" },
        { key: "charts", href: "/charts", label: "チャート", icon: "line" },
        { key: "portfolio", href: "/portfolio", label: "仮想ポートフォリオ", icon: null, sub: true },
        { key: "optimization", href: "/optimization", label: "最適化", icon: "sliders" },
        { key: "compare", href: "/compare", label: "比較", icon: "layers" },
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

  /* Distinct non-color state icons (12x12, stroke-width 1.6) */
  const MODE_ICONS = {
    demo: '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2l5.5 3v6L8 14l-5.5-3V5L8 2z"/><path d="M8 8l5.5-3M8 8v6M8 8L2.5 5"/></svg>',
    market: '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 11l3.5-4 3 2.5L14 3.5"/><path d="M10.5 3.5H14V7"/></svg>',
    local: '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="1.5"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/></svg>',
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
      "body.rl-has-shell{margin:0 !important;padding:0 !important;max-width:none !important;background:#f7f6fb !important;overflow-x:hidden !important;}",
      ".rl-main-content{margin-left:216px;min-height:100vh;width:calc(100% - 216px);max-width:100%;}",
      ".rl-main-inner{max-width:1200px;margin:0 auto;padding:24px 32px 48px;}",
      "body[data-rl-page='dashboard'] .rl-main-inner{padding:0;max-width:none;}",
      ".rl-sidebar{position:fixed;top:0;left:0;bottom:0;width:216px;background:#f7f6fb;border-right:1px solid #ece8f5;display:flex;flex-direction:column;z-index:900;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Hiragino Sans','Yu Gothic',sans-serif;}",
      ".rl-sidebar-head{display:flex;align-items:center;justify-content:space-between;padding:16px 16px 12px;}",
      ".rl-brand{display:inline-flex;align-items:center;text-decoration:none;color:#18171f;font-weight:600;font-size:1rem;letter-spacing:-0.02em;min-height:44px;}",
      ".rl-env-tag{font-size:0.68rem;font-weight:500;color:#5f5c73;background:#ffffff;border:1px solid #eae6f4;border-radius:6px;padding:2px 6px;font-variant-numeric:tabular-nums;}",
      ".rl-sidebar-mode{padding:0 16px 12px;}",
      ".rl-shell-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 8px;border-radius:6px;font-size:0.74rem;font-weight:500;background:#f2effe;color:#4b3ab8;border:1px solid #dad2f8;max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}",
      ".rl-shell-badge svg{flex-shrink:0;}",
      ".rl-shell-badge.is-market{background:#f5f3ff;color:#5b21b6;border-color:#c4b5fd;}",
      ".rl-shell-badge.is-local{background:#ffffff;color:#1e293b;border-color:#cbd5e1;}",
      ".rl-nav-list{display:flex;flex-direction:column;gap:4px;padding:4px 12px 12px;flex:1;overflow-y:auto;}",
      ".rl-nav-group-label{font-size:0.7rem;font-weight:500;color:#737087;padding:12px 12px 4px;letter-spacing:0.02em;}",
      ".rl-nav-link{display:flex;align-items:center;gap:8px;min-height:44px;padding:0 12px;border-radius:8px;text-decoration:none;color:#4a485e;font-size:0.84rem;font-weight:400;border:1px solid transparent;transition:background 0.12s ease,color 0.12s ease;}",
      ".rl-nav-link svg{flex-shrink:0;color:#5f5c73;}",
      ".rl-nav-link:hover{background:#eeecf6;color:#18171f;}",
      ".rl-nav-link.is-sub{margin-left:20px;padding-left:12px;font-size:0.8rem;min-height:44px;color:#5f5c73;border-left:1px solid #dcd6ec;border-radius:0 8px 8px 0;}",
      ".rl-nav-link.is-active{background:#ffffff;color:#18171f;font-weight:500;border-color:#eae6f4;box-shadow:0 1px 3px rgba(24,23,31,0.04);}",
      ".rl-nav-link.is-sub.is-active{border-left:2px solid #6d5ce7;color:#4b3ab8;}",
      ".rl-nav-link.is-active svg{color:#6d5ce7;}",
      ".rl-sidebar-foot{padding:16px;border-top:1px solid #ece8f5;font-size:0.72rem;color:#5f5c73;line-height:1.5;}",
      ".rl-mobile-bar{display:none;position:fixed;top:0;left:0;right:0;height:56px;background:rgba(255,255,255,0.96);backdrop-filter:blur(8px);border-bottom:1px solid #eae6f4;z-index:920;padding:0 16px;align-items:center;justify-content:space-between;gap:8px;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Hiragino Sans','Yu Gothic',sans-serif;}",
      ".rl-menu-toggle{display:inline-flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:8px;border:1px solid #eae6f4;background:#ffffff;color:#18171f;cursor:pointer;flex-shrink:0;user-select:none;}",
      ".rl-menu-toggle:hover{background:#f5f3fa;border-color:#dad2f8;}",
      ".rl-mobile-title{display:inline-flex;align-items:center;text-decoration:none;color:#18171f;font-weight:600;font-size:0.96rem;letter-spacing:-0.02em;min-height:44px;}",
      ".rl-backdrop{position:fixed;inset:0;background:rgba(24,23,31,0.28);z-index:890;}",
      ".rl-backdrop[hidden]{display:none;}",
      "@media (max-width: 860px){",
      "  .rl-mobile-bar{display:flex;}",
      "  .rl-main-content{margin-left:0;width:100%;padding-top:56px;}",
      "  .rl-main-inner{padding:16px 16px 32px;}",
      "  body[data-rl-page='dashboard'] .rl-main-inner{padding:0;}",
      "  .rl-sidebar{transform:translateX(-104%);transition:transform 0.2s ease;box-shadow:0 8px 24px rgba(24,23,31,0.12);z-index:940;width:256px;max-width:84vw;}",
      "  .rl-sidebar.is-open{transform:translateX(0);}",
      "}",
    ].join("\n");
    document.head.appendChild(style);
  }

  function updateShellModeBadges(mode, label) {
    const iconSvg = MODE_ICONS[mode] || MODE_ICONS.demo;
    const badges = [
      document.getElementById("rlShellModeBadge"),
      document.getElementById("rlShellModeBadgeMobile"),
    ].filter(Boolean);
    badges.forEach((node) => {
      node.innerHTML = iconSvg + "<span>" + label + "</span>";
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
        '<span class="rl-shell-badge" id="rlShellModeBadge">' + MODE_ICONS.demo + "<span>合成デモ</span></span>" +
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
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M2 4h12M2 8h12M2 12h12"/></svg>' +
      "</div>" +
      '<a href="/" class="rl-mobile-title">RiskLens</a>' +
      '<span class="rl-shell-badge" id="rlShellModeBadgeMobile">' + MODE_ICONS.demo + "<span>合成デモ</span></span>";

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
