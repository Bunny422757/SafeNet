"use strict";

const searchTab = document.querySelector(".sn-filter-form input[name='tab']");
const workbench = document.querySelector(".sn-review-workbench");
const reviewSelection = workbench?.querySelector(".sn-review-selection");
const reviewHeading = workbench?.querySelector("#review-heading");
const emptyReview = reviewSelection?.firstElementChild;
let selectedRow = null;

function showComment(row) {
  selectedRow?.setAttribute("aria-pressed", "false");
  selectedRow = row;
  if (!row) {
    reviewSelection.replaceChildren(emptyReview);
    return;
  }
  row.setAttribute("aria-pressed", "true");
  const content = row.closest(".sn-comment").querySelector(".sn-review-content");
  reviewSelection.replaceChildren(content.cloneNode(true));
}

function showFirstComment() {
  showComment(workbench.querySelector(".tab-pane.active .sn-comment-select"));
}

if (workbench) {
  workbench.querySelectorAll(".sn-comment-select").forEach((row) => {
    row.hidden = false;
    row.addEventListener("click", () => {
      showComment(row);
      if (window.matchMedia("(max-width: 899.98px)").matches) reviewHeading.focus();
    });
  });
  workbench.classList.add("is-enhanced");
  showFirstComment();
}

$("#commentTabs").on("keydown", "a", function (event) {
  const tabs = Array.from(this.closest("[role='tablist']").querySelectorAll("[role='tab']"));
  const current = tabs.indexOf(this);
  const offset = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (!offset && event.key !== "Home" && event.key !== "End") return;
  event.preventDefault();
  const next = event.key === "Home" ? tabs[0] : event.key === "End" ? tabs.at(-1) :
    tabs[(current + offset + tabs.length) % tabs.length];
  $(next).tab("show");
  next.focus();
});

$("#commentTabs").on("shown.bs.tab", "a", function () {
  showFirstComment();
  searchTab.value = this.hash.slice(1);
  const url = new URL(location.href);
  if (url.searchParams.get("tab") !== searchTab.value) url.searchParams.delete("page");
  url.searchParams.set("tab", searchTab.value);
  history.replaceState(null, "", url);
});

document.querySelectorAll(".sn-moderation-form").forEach((form) => {
  const error = form.querySelector(".sn-form-error");
  const submits = form.querySelectorAll("button[type='submit']");
  const modal = $(form.closest(".modal"));
  modal.on("show.bs.modal", (event) => {
    form.reset();
    form.elements.comment_id.value = event.relatedTarget.dataset.commentId;
    form.elements.context.value = event.relatedTarget.dataset.commentText;
    error.hidden = true;
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (form.getAttribute("aria-busy") === "true") return;
    const dataToSend = new FormData(form, event.submitter);
    submits.forEach((button) => { button.disabled = true; });
    form.setAttribute("aria-busy", "true");
    error.hidden = true;
    try {
      const response = await fetch(form.action, { method: "POST", body: dataToSend });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        throw new Error(data.error || "The action could not be completed. Try again.");
      }
      location.reload();
    } catch (failure) {
      error.textContent = failure.message;
      error.hidden = false;
    } finally {
      submits.forEach((button) => { button.disabled = false; });
      form.removeAttribute("aria-busy");
    }
  });
});

document.querySelectorAll(".sn-sync-form").forEach((form) => {
  form.addEventListener("submit", () => {
    const button = form.querySelector("button[type='submit']");
    button.disabled = true;
    button.textContent = "Synchronizing?";
    form.setAttribute("aria-busy", "true");
  });
});
