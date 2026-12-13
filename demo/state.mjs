const sample = (id, author, text, language, predicted, category, bert, adapted, disagreement = false) =>
  ({ id, author, text, language, predicted, category, bert, adapted, disagreement,
    status: predicted, correction: null });

export const initial = [
  sample(1, "Workshop viewer 01", "Did you actually build this yourself? The title feels misleading.", "English", "review", "Personal criticism", 18, 74, true),
  sample(2, "Workshop viewer 02", "The steps are hard to follow. Could you label the tools?", "English", "review", "Uncertain context", 29, 41),
  sample(3, "Workshop viewer 03", "వీడియో బాగుంది! మీరు ఏ పరికరాలు ఉపయోగించారు?", "Telugu script", "review", "Language review", 11, 27),
  sample(4, "Workshop viewer 04", "Bagundi, next time full setup kuda chupinchandi.", "Romanized Telugu", "review", "Uncertain context", 24, 38),
  sample(5, "Workshop viewer 05", "That advice sounds reckless, especially for beginners.", "English", "review", "Personal criticism", 43, 57),
  sample(6, "Workshop viewer 06", "I read that line as sarcasm, but I'm not sure.", "English", "review", "Uncertain context", 31, 53),
  sample(7, "Workshop viewer 07", "You explained the last step well.", "English", "neutral", "Neutral", 8, 10),
  sample(8, "Workshop viewer 08", "Thanks for the printable checklist.", "English", "neutral", "Neutral", 3, 7),
  sample(9, "Workshop viewer 09", "That close-up helped me see where the bolt goes.", "English", "neutral", "Neutral", 7, 12),
  sample(10, "Workshop viewer 10", "You are hopeless at this. Stop making tutorials.", "English", "toxic", "Personal criticism", 88, 94),
];

export const incoming = [
  sample(11, "Workshop viewer 11", "Do you have a slower version of the sanding sequence?", "English", "neutral", "Neutral", 6, 9),
  sample(12, "Workshop viewer 12", "The first part was fine, but that final instruction could be clearer.", "English", "review", "Uncertain context", 20, 59, true),
];

export const statuses = { review: "Needs review", neutral: "Neutral", toxic: "Flagged" };
export const pageSize = 4;
export const emptyFilters = { text: "", language: "", category: "", disagreement: false };
export const newState = () => ({
  comments: initial.map(item => ({ ...item })),
  activity: ["Fictional workshop comments loaded."],
  synced: false,
});

export function findComments(comments, status, filters) {
  const query = filters.text.trim().toLowerCase();
  return comments.filter(item => item.status === status
    && (!query || [item.author, item.text].some(value => value.toLowerCase().includes(query)))
    && (!filters.language || item.language === filters.language)
    && (!filters.category || (item.correction?.category ?? item.category) === filters.category)
    && (!filters.disagreement || item.disagreement));
}

export function paginate(comments, page) {
  const total = Math.max(1, Math.ceil(comments.length / pageSize));
  const current = Math.max(1, Math.min(page, total));
  return { items: comments.slice((current - 1) * pageSize, current * pageSize), current, total };
}

export function sync(state) {
  if (state.synced) return 0;
  state.comments.push(...incoming.map(item => ({ ...item })));
  state.activity.unshift("Simulated sync added 2 sample comments.");
  state.synced = true;
  return incoming.length;
}

export function correct(state, id, status, category) {
  const item = state.comments.find(comment => comment.id === id);
  if (!item || !["neutral", "toxic"].includes(status)
      || (status === "toxic" && !["Personal criticism", "Harassment", "Other"].includes(category))) {
    return false;
  }
  item.status = status;
  item.correction = { status, category: status === "neutral" ? "Neutral" : category };
  state.activity.unshift(`${item.author} marked ${statuses[status].toLowerCase()}.`);
  return true;
}
