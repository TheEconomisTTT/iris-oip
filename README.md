# Iris · KServe REST v2

Сервис определяет вид ириса по четырём измерениям в сантиметрах. Имя модели `iris`, версия `1`, порт контейнера `8080`, протокол `rest`. Для проверки нужен адрес образа без префикса `https://`.

[Результаты нагрузочного теста](LOAD_REPORT.md)

## Локальный запуск

Из корня проекта с установленным Docker и BuildKit выполните

```bash
docker build --platform linux/amd64 -t iris-submit:1 .
docker run --rm -p 8080:8080 iris-submit:1
```

В другом терминале можно сделать запрос

```bash
curl -fsS http://localhost:8080/v2/models/iris/infer \
  -H 'Content-Type: application/json' \
  -d '{"id":"demo","inputs":[{"name":"input","shape":[1,4],"datatype":"FP32","data":[5.1,3.5,1.4,0.2]}]}'
```

Для этого цветка результат примерно такой

```json
{
  "model_name": "iris",
  "model_version": "1",
  "id": "demo",
  "outputs": [
    {"name": "output", "shape": [1, 3], "datatype": "FP32", "data": [0.99163246, 0.00614492, 0.00222260]}
  ]
}
```

Порядок чисел на входе — длина чашелистика, ширина чашелистика, длина лепестка и ширина лепестка. Один запрос описывает один цветок. Допускаются плоский массив и массив с одной строкой. Порядок вероятностей на выходе — setosa, versicolor, virginica. В примере первая вероятность самая большая, поэтому ответ — setosa.

## Публикация через GitHub Actions

1. Создайте пустой репозиторий на GitHub, например `iris-oip`. Распакуйте проект. Файл `Dockerfile` и папка `.github` должны находиться в корне репозитория. Подключать Git LFS не требуется.
2. Выполните команды в каталоге проекта. Замените `USERNAME` и при необходимости имя репозитория.

```bash
git init -b main
git add .
git commit -m "Serve Iris via KServe REST v2"
git remote add origin https://github.com/USERNAME/iris-oip.git
git push -u origin main
```

3. В разделе **Actions** откройте **Build and publish**. При push в `main` или `master`, а также при ручном запуске workflow собирает Linux/amd64 и публикует в GHCR теги `latest` и SHA коммита. Используется встроенный `GITHUB_TOKEN` с правом `packages: write`. Адрес показан в итогах запуска.
4. После первой публикации откройте **Packages → iris-oip → Package settings → Change visibility → Public**. У нового пакета GHCR по умолчанию закрытый доступ, даже когда репозиторий открыт. Если организация запрещает публичные пакеты, нужен репозиторий в аккаунте с такой возможностью.
5. Для сдачи укажите `ghcr.io/username/iris-oip:latest` или тег с SHA нужного коммита. Замените `username` на логин в нижнем регистре. Протокол `rest`, имя модели `iris`, порт `8080`.

Для проверки анонимного доступа с Linux или macOS подставьте свой адрес в команду

```bash
docker --config "$(mktemp -d)" pull ghcr.io/username/iris-oip:latest
```

## HTTP API

| Метод | Путь | Что возвращает |
|---|---|---|
| GET | `/v2` | Имя и версия сервера, список расширений |
| GET | `/v2/health/live` | Состояние процесса |
| GET | `/v2/health/ready` | Готовность сервера |
| GET | `/v2/models/iris` | Вход и выход модели |
| GET | `/v2/models/iris/ready` | Готовность модели |
| POST | `/v2/models/iris/infer` | Вероятности трёх классов |

В трёх последних маршрутах можно заменить `/iris` на `/iris/versions/1`. При ошибке тела запроса возвращается HTTP 400 и JSON с ключом `error`. Для неизвестной модели или версии возвращается 404. [Спецификация REST](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md).

## Модель и зависимости

В проект входит исходная [ONNX-модель Ritual-Net](https://huggingface.co/Ritual-Net/iris-classification/tree/273d867c65e8e5fa5c64c23dcf19738282452beb) размером 12 631 байт. Условия BSD-3-Clause и SHA-256 приведены в `MODEL-LICENSE.txt`. Сервис загружает модель при старте и работает без подключения к Hugging Face.

Преобразование измерений перед инференсом выбрано для этого API. В карточке модели нет параметров нормализации. Для каждого признака сервис вычитает среднее и делит на стандартное отклонение по 150 строкам [UCI iris.data](https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data) с делителем 150. Константы находятся в `model.py`. Вход и выход имеют тип FP32. Промежуточные расчёты используют FP64, чтобы большие допустимые входы не давали бесконечность.

FastAPI обслуживает маршруты, Uvicorn принимает HTTP, а `onnx.reference.ReferenceEvaluator` выполняет граф. NumPy устанавливается вместе с `onnx` и используется для массивов. Дополнительный движок ONNX Runtime не нужен. При обычной сборке секреты не нужны. Необязательный `pip_cert` позволяет подключить набор доверенных сертификатов на время установки в сети с прокси.
