param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("train-all", "test", "run-api", "run-frontend")]
    [string]$Task
)

switch ($Task) {
    "train-all" {
        python training/train_dengue_forecast.py
        python training/train_typhoid_forecast.py
        python training/train_identification.py
    }
    "test" {
        pytest -v
        python test_pipeline.py
    }
    "run-api" {
        python main.py
    }
    "run-frontend" {
        npm --prefix frontend run dev
    }
}
