document.querySelectorAll("[data-prediction-form]").forEach((form) => {
  form.addEventListener("submit", () => {
    const button = form.querySelector("[data-submit-button]");
    const label = form.querySelector("[data-button-label]");
    const status = form.querySelector("[data-form-status]");
    if (button && label && status) {
      button.disabled = true;
      label.textContent = "Estimating...";
      status.textContent = "Preparing the estimate.";
      form.setAttribute("aria-busy", "true");
    }
  });
});
