/* Plain-language descriptions shared by the interactive transformer anatomy. */
export const STAGES = {
  tokens: { label: 'Tokens', plain: 'Your text, chopped into pieces. "Paris" is one piece; rarer words split into several.', tool: null },
  embed: { label: 'Embedding', plain: 'Each token becomes a list of 768 numbers — the model\'s first guess at what the word means, before any context.', tool: null },
  resid: { label: 'Residual stream', plain: 'A shared workspace running the whole height of the model. Every part reads from it and adds its result back. Nothing is ever overwritten, which is exactly why we can ask who contributed what.', tool: 'Logit lens reads this at every layer' },
  attn: { label: 'Attention heads', plain: 'These move information between words. One head might notice "the second time John appears" and carry that fact forward. 12 per layer, 144 in total.', tool: 'Patching and ablation act here' },
  mlp: { label: 'MLP', plain: 'A small network that thinks about one position at a time — no moving between words. Roughly two-thirds of the model\'s parameters live here.', tool: 'The scope finding is about these' },
  unembed: { label: 'Unembedding', plain: 'The final contents of the workspace get turned into a score for every possible next word.', tool: 'Direct logit attribution splits this score by component' },
  logits: { label: 'Prediction', plain: 'One score per word in the vocabulary. Highest score wins.', tool: null },
}
