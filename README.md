# German traffic sign recognition

This project separates two tasks. YOLOv8 locates signs in a scene, and a PyTorch CNN assigns each crop to one of 43 GTSRB classes.

**Reported result** — The CNN exceeded 99% test accuracy on cropped GTSRB signs. Full-video performance also depends on the detector finding each sign and producing a usable crop.

[Watch the processed video](video/output_with_cnn.mp4) · [Explore the combined pipeline](notebooks/YOLO_CNN.ipynb)

## Classify a cropped sign

From the repository root in a Python virtual environment, run

```sh
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1
```

Open [the API documentation](http://127.0.0.1:8000/docs) and use **POST /predict** to upload an image in the `file` field. The response includes `class_index` and `class_name`. This endpoint runs the CNN only. Use a single cropped sign rather than an entire road scene.

## Revisit the experiments

1. [Prepare GTSRB](notebooks/data_processing.ipynb). Training images use class folders numbered 0 through 42. The flat test folder uses labels from `Test.csv`.
2. [Inspect the loader](notebooks/datasetandloader.ipynb). The training folder order determines the model’s output indices. Preserve the mapping in [app.py](app.py) when changing checkpoints.
3. [Review evaluation](notebooks/eval_visualization.ipynb) and compare with the [YOLO experiment](notebooks/YOLO.ipynb). The detection notebooks require additional tooling beyond the API requirements. The [training script](src/CNN_main.py) also uses local dataset paths that need editing. The [shared CNN](src/model.py) can be imported without loading the training data.

## References
- [GTSRB dataset on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)  
- [PyTorch ImageFolder Documentation](https://pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html)
