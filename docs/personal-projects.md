---
source: personal-projects
organisation: personal
role: developer
period: 2023-04 to present
type: personal project
---

# Personal projects

## Arbitrage betting tool (April 2023 to July 2025)

From April 2023 to July 2025 I ran an arbitrage betting tool that I built myself as a personal project. Arbitrage betting means backing every outcome of a match at different betting providers when their odds disagree enough to guarantee a profit. My tool was a multithreaded web scraper that monitored betting markets across providers and flagged these opportunities. The pipeline combined the scraper, Google Sheets and notifications on my phone, so I heard about an opportunity as soon as it appeared. It logged only opportunities above a 4% margin.

I earned over €10,000 with the arbitrage betting tool, placing most bets by hand. I also programmed it to place bets itself, but with the double checks I wanted, automatic betting was too slow: an opportunity can disappear within minutes.

## Treasure hunt solver in Python (information theory puzzle)

As a personal project I wrote a Python program that solves a treasure hunt puzzle in a game I used to play. The treasure is buried at one of 117 known locations. A device tells you how close you are on seven levels (incredibly hot, very hot, hot, warm, cold, very cold and ice cold), and whether you are warmer or colder than at your previous stop. You can teleport to fixed spots, and the program picks the best first four teleports to use. One possible feedback sequence for four stops is: 1. cold; 2. ice cold, colder; 3. hot, warmer; 4. hot, warmer.

First I extracted the x and y coordinates of every treasure location and teleport. I measured in the game the distance at which each of the seven levels starts, so the program could simulate the device. The program then went through every combination of 4 teleports and, for each treasure location, recorded the feedback code that location would produce. It grouped the locations by feedback code and calculated two scores for each combination. The first is the entropy of the feedback, an information theory measure of how evenly a combination splits the locations. The second is the worst case: the largest group of locations that share one code. I ranked by the worst case, because it fit this scenario better: it tells you the most locations you could have left to dig.

The game has 40+ teleports, and the number of combinations grows too fast to check them all, so I limited the search to the 23 teleports I carried in the game and merged teleports that sat close together. The best combination of four teleports leaves at most 6 of the 117 treasure locations in the worst case.

## RAG chatbot about my experience (November 2026 onwards)

Since November 2026 I have been building a chatbot that answers questions about my experience, as a project to learn retrieval-augmented generation (RAG). It searches a set of markdown files, one per place where I gained experience, and passes the best-matching sections to a language model. The first version runs locally: Ollama serves the embedding model (nomic-embed-text) and the chat model (qwen3:4b-instruct), and numpy computes the cosine similarity between the question and each section.
