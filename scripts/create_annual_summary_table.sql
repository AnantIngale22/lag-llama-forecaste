-- Create annual summary table for 2020 actual values
CREATE TABLE IF NOT EXISTS annual_physician_summary (
    id SERIAL PRIMARY KEY,
    year VARCHAR(4) NOT NULL,
    company_id INTEGER NOT NULL,
    company_name VARCHAR(255),
    physician_id INTEGER NOT NULL,
    physician_name VARCHAR(255) NOT NULL,
    total_annual_amount NUMERIC(12,2) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Insert 2020 data aggregated by company and physician
INSERT INTO annual_physician_summary (year, company_id, company_name, physician_id, physician_name, total_annual_amount)
SELECT 
    '2020' as year,
    pt.company_id,
    COALESCE(comp.name, 'Company ' || pt.company_id) as company_name,
    pt.customer_id as physician_id,
    COALESCE(c.customer_name, 'Physician ' || pt.customer_id) as physician_name,
    SUM(pt.amount) as total_annual_amount
FROM purchase_transactions pt
LEFT JOIN customers c ON c.id = pt.customer_id
LEFT JOIN companies comp ON comp.id = pt.company_id
WHERE pt.year = '20'  -- 2020 data
GROUP BY pt.company_id, comp.name, pt.customer_id, c.customer_name
ORDER BY pt.company_id, total_annual_amount DESC;

-- Create index for faster queries
CREATE INDEX IF NOT EXISTS idx_annual_summary_company_year ON annual_physician_summary(company_id, year);
CREATE INDEX IF NOT EXISTS idx_annual_summary_physician ON annual_physician_summary(physician_id);