/**
 * ThemeManager: Light / Dark OKLCH theme controller with localStorage persistence
 * and automatic OS prefers-color-scheme synchronization.
 */
(function () {
  const STORAGE_KEY = "hc_platform_theme";

  class ThemeManager {
    constructor(targetDoc) {
      this.doc = targetDoc || document;
      this.mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
      this.init();
    }

    getSavedTheme() {
      try {
        return window.localStorage.getItem(STORAGE_KEY);
      } catch (e) {
        return null;
      }
    }

    getSystemTheme() {
      return this.mediaQuery && this.mediaQuery.matches ? "dark" : "light";
    }

    resolveTheme() {
      const saved = this.getSavedTheme();
      if (saved === "light" || saved === "dark") return saved;
      return this.getSystemTheme();
    }

    applyTheme(theme) {
      const resolved = theme === "light" ? "light" : "dark";
      this.doc.documentElement.setAttribute("data-theme", resolved);
      if (this.doc.body) {
        this.doc.body.setAttribute("data-theme", resolved);
      }
      return resolved;
    }

    setTheme(theme) {
      try {
        if (theme === "system") {
          window.localStorage.removeItem(STORAGE_KEY);
        } else {
          window.localStorage.setItem(STORAGE_KEY, theme);
        }
      } catch (e) {}
      return this.applyTheme(this.resolveTheme());
    }

    toggle() {
      const current = this.doc.documentElement.getAttribute("data-theme") || this.resolveTheme();
      const next = current === "dark" ? "light" : "dark";
      return this.setTheme(next);
    }

    init() {
      this.applyTheme(this.resolveTheme());
      if (this.mediaQuery && this.mediaQuery.addEventListener) {
        this.mediaQuery.addEventListener("change", () => {
          if (!this.getSavedTheme()) {
            this.applyTheme(this.getSystemTheme());
          }
        });
      }
    }
  }

  try {
    const parentDoc = window.parent && window.parent.document ? window.parent.document : document;
    window.parent.ThemeManagerInstance = new ThemeManager(parentDoc);
  } catch (e) {
    window.ThemeManagerInstance = new ThemeManager(document);
  }
})();
