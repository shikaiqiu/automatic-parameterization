# A graph network over its number of nodes

`gnn.py` classifies the nodes of a dense stochastic block model with two rounds of sum aggregation,
h <- relu(W_s h + gamma W_m sum_j A_ij h_j), trained full-batch with Adam at width 64. A node's degree grows as the
number of nodes N, and AutoP's answer from N0 = 64 sets the message weights' initialization and learning rate as
N^-1 and their epsilon as N, the 1/N of mean aggregation. Sum aggregation with gamma at one over the base graph's
mean degree and every hyperparameter fixed is the comparison. Each run trains on one graph and is measured on a
fresh graph of the same size.

From this folder, with the repository root on `PYTHONPATH`:

    python solve.py adjdata                      # AutoP's answer, answers/gnn_adjdata.json (seconds)
    python run.py jobs > jobs.txt                # 338 runs: N from 64 to 4096, 13 learning rates, two seeds
    bash ../run_jobs.sh run.py jobs.txt          # results in res/, P=8 runs at a time by default
    python figure.py res gnn.pdf

`python solve.py adj` and `python solve.py all` solve the program that closes over its adjacency and the one
that sums over every node, which give the same answer (the suite's `gnn-*-nodes` cases).
