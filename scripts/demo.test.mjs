import test from "node:test";
import assert from "node:assert/strict";
import { correct, emptyFilters, findComments, newState, paginate, sync } from "../demo/state.mjs";

test("search matches fictional text and author", () => {
  const { comments } = newState();
  assert.equal(findComments(comments, "review", { ...emptyFilters, text: "FEELS MISLEADING" })[0].id, 1);
  assert.equal(findComments(comments, "neutral", { ...emptyFilters, text: "viewer 07" })[0].id, 7);
});
test("language, category, disagreement, and status filters compose", () => {
  const { comments } = newState();
  assert.deepEqual(findComments(comments, "review", {
    ...emptyFilters, language: "English", category: "Personal criticism", disagreement: true,
  }).map(item => item.id), [1]);
  assert.equal(findComments(comments, "review", { ...emptyFilters, language: "Telugu script" }).length, 1);
});
test("pagination bounds the page after filters change", () => {
  const result = paginate(findComments(newState().comments, "review", emptyFilters), 2);
  assert.deepEqual(result.items.map(item => item.id), [5, 6]);
  assert.equal(paginate([], 9).current, 1);
});
test("correction preserves the preset, moves queues, and records activity", () => {
  const state = newState();
  assert.equal(correct(state, 1, "toxic", ""), false);
  assert.equal(correct(state, 1, "neutral", ""), true);
  const item = findComments(state.comments, "neutral", emptyFilters).find(comment => comment.id === 1);
  assert.deepEqual(item.correction, { status: "neutral", category: "Neutral" });
  assert.equal(item.predicted, "review");
  assert.equal(item.adapted, 74);
  assert.match(state.activity[0], /marked neutral/);
  assert.equal(newState().comments[0].status, "review");
});
test("simulated sync adds the same fixture only once", () => {
  const state = newState();
  assert.equal(sync(state), 2);
  assert.equal(sync(state), 0);
  assert.equal(state.comments.length, 12);
});
