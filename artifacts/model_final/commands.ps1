# Project root. Only the last command launches an interactive preview.
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\model_final.ps1 freeze
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\model_final.ps1 train
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\model_final.ps1 evaluate
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\model_final.ps1 predict .\artifacts\stage05\private\adaptation\references\peace\rgb.png .\artifacts\model_final\private\single_example --config .\artifacts\model_final\recommended_config.json
# Optional future camera preview, waits for Start camera and uses read-only debug mode.
# powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_stage05.ps1 --mode debug --config .\artifacts\model_final\recommended_config.json
