# Bookiverse

Bookiverse is a project made for book lovers, people that want to go deeper on their reading adventure. With this project, users can use their owned books to evalute themselves on how much did they learned from the book (or, talkng about novels, how much of the story they remember). 

This project is also intended to apply and deepen AI engineering concepts like tokenization, embeddings, RAG, and others.

## Planned features

- Generate trivia from the users' owned books

## Grounding check

Because models could have been trained with the book the user wants to use as input, there's a way to test if the model
will actually answer based on the input data (complete book or fragment) or it will answer based on its training:
Give the model a question that is highly specific about the book, and make it answer without providing the passage. 
Here's an example of how it resulted for me when doing this test:

| Condition | Model | Runs | Correct |
|---|---|---|---|
| Without passage (closed-book) | Haiku 5.5 | 5 | 0/5 (all answered A) |
| With passage | Haiku 5.5 | 5 | 5/5 |
