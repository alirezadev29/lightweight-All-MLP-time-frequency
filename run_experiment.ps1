param($dataset, $graph_k)
$python = "venv\Scripts\python.exe"
$args = @(
    "main.py",
    "--dataset", $dataset,
    "--data_path", $dataset,
    "--use_graph", "True",
    "--graph_k", $graph_k,
    "--use_gpu", "False"
)
& $python $args