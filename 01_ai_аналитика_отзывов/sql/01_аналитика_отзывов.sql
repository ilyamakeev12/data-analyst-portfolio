-- 1. Общие показатели
SELECT
    COUNT(*) AS всего_отзывов,
    ROUND(AVG(оценка), 2) AS средняя_оценка,
    COUNT(*) FILTER (WHERE оценка <= 2) AS негативные_отзывы,
    ROUND(
        COUNT(*) FILTER (WHERE оценка <= 2) * 100.0 / COUNT(*), 2
    ) AS доля_негатива_процентов
FROM kaspi_reviews.отзывы;

-- 2. Рейтинг и негатив по категориям
SELECT
    категория,
    COUNT(*) AS количество_отзывов,
    ROUND(AVG(оценка), 2) AS средняя_оценка,
    COUNT(*) FILTER (WHERE оценка <= 2) AS негативные_отзывы,
    ROUND(
        COUNT(*) FILTER (WHERE оценка <= 2) * 100.0 / COUNT(*), 2
    ) AS доля_негатива_процентов
FROM kaspi_reviews.отзывы
GROUP BY категория
ORDER BY доля_негатива_процентов DESC;

-- 3. Категории с наибольшим количеством негатива
SELECT
    категория,
    COUNT(*) AS негативные_отзывы
FROM kaspi_reviews.отзывы
WHERE оценка <= 2
GROUP BY категория
ORDER BY негативные_отзывы DESC
LIMIT 10;

-- 4. Распределение тональности по категориям
SELECT
    категория,
    COUNT(*) FILTER (
        WHERE тональность_по_оценке = 'негативная'
    ) AS негативные,
    COUNT(*) FILTER (
        WHERE тональность_по_оценке = 'нейтральная'
    ) AS нейтральные,
    COUNT(*) FILTER (
        WHERE тональность_по_оценке = 'позитивная'
    ) AS позитивные
FROM kaspi_reviews.отзывы
GROUP BY категория
ORDER BY категория;

-- 5. Повторяющиеся тексты
SELECT
    COUNT(*) AS строк_с_повторяющимся_текстом
FROM kaspi_reviews.отзывы
WHERE дубликат_текста = TRUE;
