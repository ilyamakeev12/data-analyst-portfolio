CREATE OR REPLACE VIEW kaspi_reviews.аналитика_категорий AS
SELECT
    CASE категория
        WHEN 'smartphones' THEN 'Смартфоны'
        WHEN 'big-home-appl' THEN 'Крупная бытовая техника'
        WHEN 'small-home-appl' THEN 'Малая бытовая техника'
        WHEN 'kitchen-home-appl' THEN 'Техника для кухни'
        WHEN 'headphones' THEN 'Наушники'
        WHEN 'beauty' THEN 'Красота и уход'
        WHEN 'tires' THEN 'Шины'
        WHEN 'climate-equipment' THEN 'Климатическая техника'
        WHEN 'car-electronics' THEN 'Автоэлектроника'
        WHEN 'perfumes' THEN 'Парфюмерия'
        WHEN 'watches' THEN 'Часы'
        WHEN 'car-audio' THEN 'Автоакустика'
        WHEN 'wearables' THEN 'Носимые устройства'
        WHEN 'power-banks' THEN 'Внешние аккумуляторы'
        WHEN 'portable-speakers' THEN 'Портативные колонки'
        WHEN 'books' THEN 'Книги'
        WHEN 'memory-cards' THEN 'Карты памяти'
        ELSE категория
    END AS категория,
    COUNT(*) AS количество_отзывов,
    ROUND(AVG(оценка), 2) AS средняя_оценка,
    COUNT(*) FILTER (WHERE оценка <= 2) AS негативные_отзывы,
    ROUND(
        COUNT(*) FILTER (WHERE оценка <= 2) * 100.0 / COUNT(*), 2
    ) AS доля_негатива
FROM kaspi_reviews.отзывы
GROUP BY категория;

CREATE OR REPLACE VIEW kaspi_reviews.аналитика_оценок AS
SELECT
    оценка,
    COUNT(*) AS количество_отзывов,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS доля_процентов
FROM kaspi_reviews.отзывы
GROUP BY оценка;
