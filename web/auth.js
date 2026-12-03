(() => {
  "use strict";

  function loginRedirectUrl() {
    const next = window.location.pathname + window.location.search;
    if (!next || next === "/" || next === "/login" || next === "/login.html") {
      return "/login.html";
    }
    return `/login.html?next=${encodeURIComponent(next)}`;
  }

  function redirectToLogin() {
    if (window.location.pathname === "/login.html" || window.location.pathname === "/login") {
      return;
    }
    window.location.replace(loginRedirectUrl());
  }

  const nativeFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const resp = await nativeFetch(input, init);
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (resp.status === 401 && !url.includes("/api/auth/login")) {
      redirectToLogin();
    }
    return resp;
  };

  async function verifySession() {
    try {
      const resp = await nativeFetch("/api/auth/me", { cache: "no-store" });
      if (resp.status === 401) {
        redirectToLogin();
        return;
      }
      if (!resp.ok) return;
      const data = await resp.json();
      const userEl = document.getElementById("auth-user");
      if (userEl && data.username) {
        userEl.textContent = data.username;
        userEl.classList.remove("hidden");
      }
    } catch (_) {}
  }

  window.addEventListener("pageshow", (event) => {
    if (event.persisted) {
      verifySession();
    }
  });

  document.addEventListener("DOMContentLoaded", () => {
    const logoutBtn = document.getElementById("logout-btn");
    if (logoutBtn) {
      logoutBtn.addEventListener("click", async () => {
        logoutBtn.disabled = true;
        try {
          await nativeFetch("/api/auth/logout", { method: "POST" });
        } finally {
          window.location.replace("/login.html");
        }
      });
    }
    verifySession();
  });
})();
