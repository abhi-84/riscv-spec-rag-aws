# Raw source documents (RISC-V spec PDFs). Private, versioned, encrypted.
resource "aws_s3_bucket" "docs" {
  bucket = "riscv-spec-docs-51e315" # bucket names are global; reuse the state bucket's suffix
}

resource "aws_s3_bucket_versioning" "docs" {
  bucket = aws_s3_bucket.docs.id
  versioning_configuration {
    status = "Enabled" # overwritten or deleted PDFs can be recovered
  }
}

resource "aws_s3_bucket_public_access_block" "docs" {
  bucket                  = aws_s3_bucket.docs.id
  block_public_acls       = true # no object can ever be made public
  ignore_public_acls      = true
  block_public_policy     = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256" # S3-managed keys: free, encrypted at rest
    }
  }
}

output "docs_bucket" {
  value = aws_s3_bucket.docs.bucket
}
