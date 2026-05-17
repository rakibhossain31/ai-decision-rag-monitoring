# Model Monitoring Guide

A deployed AI system should be monitored after release. Monitoring should include request volume, latency, error rate, input data drift, retrieval quality, answer confidence, feedback rating, and unexpected changes in decision recommendations.

Low retrieval scores may indicate that users are asking questions not covered by the indexed documents. In this situation, teams should add better documents, improve chunking, or review the search query.

Poor feedback ratings may indicate incorrect answers, missing citations, unclear explanations, or evidence that does not support the response.

Decision systems should be reviewed regularly. If risk levels increase or evidence coverage decreases, the system should be investigated before teams continue relying on it.

A feedback loop is important. User feedback and corrected answers should be stored and reviewed during future system improvements.
