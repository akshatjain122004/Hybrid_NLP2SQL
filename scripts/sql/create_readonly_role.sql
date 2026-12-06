CREATE ROLE nl2sql_readonly LOGIN PASSWORD '<STRONG_PASSWORD>';
GRANT CONNECT ON DATABASE neondb TO nl2sql_readonly;
GRANT USAGE ON SCHEMA public TO nl2sql_readonly;
GRANT SELECT ON categories, suppliers, products, customers, employees, orders, order_items, payments TO nl2sql_readonly;
ALTER ROLE nl2sql_readonly SET default_transaction_read_only = on;
ALTER ROLE nl2sql_readonly SET statement_timeout = '10s';
