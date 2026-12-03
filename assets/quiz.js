// Shared quiz and recall widgets.
//
// Multiple choice:
//   <div class="quiz"><script type="application/json">[{"q": "...", "options": ["right", "wrong", ...], "why": "..."}]</script></div>
//   The FIRST option is the correct one; options are shuffled on screen so position gives nothing away.
//   Write every option with the same number of words, so length gives nothing away either.
// Recall:           <div class="recall"><textarea></textarea><button>Show a model answer</button><div class="model-answer">...</div></div>
(function () {
  function shuffle(items) {
    const copy = items.slice();
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  function buildQuiz(container) {
    const questions = JSON.parse(container.querySelector('script[type="application/json"]').textContent);
    let answered = 0;
    let right = 0;
    const score = document.createElement("p");
    score.className = "score";

    questions.forEach((question, index) => {
      const card = document.createElement("div");
      card.className = "question";
      const prompt = document.createElement("div");
      prompt.className = "prompt";
      prompt.textContent = `${index + 1}. ${question.q}`;
      const options = document.createElement("div");
      options.className = "options";
      const why = document.createElement("div");
      why.className = "why";
      why.innerHTML = question.why;

      const correct = question.options[0];
      shuffle(question.options).forEach((text) => {
        const button = document.createElement("button");
        button.className = "option";
        button.textContent = text;
        button.addEventListener("click", () => {
          const buttons = options.querySelectorAll("button");
          buttons.forEach((other) => {
            other.disabled = true;
            if (other.textContent === correct) other.classList.add("right");
          });
          if (text !== correct) button.classList.add("wrong");
          else right++;
          answered++;
          card.classList.add("answered");
          score.textContent =
            answered === questions.length
              ? `${right} of ${questions.length} right. ${right === questions.length ? "Come back in a few days and try again without rereading." : "Reread the sections behind the ones you missed, then try again tomorrow."}`
              : `${right} of ${answered} right so far.`;
        });
        options.appendChild(button);
      });

      card.append(prompt, options, why);
      container.appendChild(card);
    });
    container.appendChild(score);
  }

  function buildRecall(container) {
    const button = container.querySelector("button");
    button.addEventListener("click", () => {
      container.classList.add("revealed");
      button.textContent = "Compare: what did you leave out?";
      button.disabled = true;
    });
  }

  document.querySelectorAll(".quiz").forEach(buildQuiz);
  document.querySelectorAll(".recall").forEach(buildRecall);
})();
