# Claude Code MCP Test Prompts

This file contains test prompts to be used in Claude Code to validate the DNABERT MCP integration.

## Test Data Setup

Use these test files:
- Small dataset: `examples/data/ft/6/dev.tsv` (1,000 sequences)
- Large dataset: `examples/data/ft/6/train.tsv` (32,366 sequences)

## Basic Tool Discovery Tests

### Test 1: List Available MCP Tools
```
What MCP tools are available from DNABERT? Give me a brief description of each tool.
```

**Expected:** Should list 20 tools including job management, sync embedding tools, and submit tools.

### Test 2: Tool Details
```
Explain how to use the extract_dna_embeddings_v2 tool, including all parameters and what each one does.
```

**Expected:** Should provide detailed parameter information from the tool's docstring.

## Sync Tool Tests (Quick Operations)

### Test 3: Basic DNA Embedding Extraction
```
Use the extract_dna_embeddings tool to extract embeddings from the file examples/data/ft/6/dev.tsv.
Save the output to tests/results/basic_embeddings.npy with these settings:
- k_mer: 6
- pooling_strategy: cls
- max_seq_length: 100
- max_rows: 50

Show me the results and confirm the output file was created.
```

**Expected:**
- Tool executes in < 2 minutes
- Returns success status with file path
- Output file exists with reasonable size

### Test 4: Enhanced Embedding Extraction (V2)
```
Use the extract_dna_embeddings_v2 tool on the same file with these parameters:
- input_file: examples/data/ft/6/dev.tsv
- output_file: tests/results/enhanced_embeddings.npy
- k_mer: 6
- pooling_strategy: mean
- batch_size: 16
- max_rows: 100

Compare the results with the previous test and explain any differences.
```

**Expected:**
- Tool executes successfully
- Different pooling strategy produces different embeddings
- Better memory efficiency with batching

### Test 5: Error Handling Test
```
Try to run extract_dna_embeddings with an invalid file path:
- input_file: /nonexistent/file.tsv
- output_file: tests/results/error_test.npy

What error message do you get? Is it helpful?
```

**Expected:**
- Clear error message about file not found
- Structured error response
- No crash or timeout

## Submit API Tests (Long-Running Operations)

### Test 6: Submit Background Job
```
Submit a background embedding extraction job using submit_dna_embeddings_v2 with:
- input_file: examples/data/ft/6/dev.tsv
- output_dir: tests/results/submit_test
- k_mer: 6
- pooling_strategy: cls
- job_name: test_background_job
- max_rows: 200

Show me the job_id and initial status.
```

**Expected:**
- Returns job_id immediately
- Status is "submitted" or "pending"
- Provides instructions for checking progress

### Test 7: Monitor Job Progress
```
Check the status of the job from Test 6. Use the job_id from the previous test.
```

**Expected:**
- Returns current status (pending/running/completed/failed)
- Shows timestamps and progress information

### Test 8: Get Job Results
```
Once the job from Test 6 is completed, get its results and logs. Show me:
1. Final job status
2. Job results
3. Last 10 lines of job logs
```

**Expected:**
- Results show successful completion
- Output files are created in specified directory
- Logs show execution progress without errors

### Test 9: List All Jobs
```
List all submitted jobs and their current status. Filter for completed jobs only.
```

**Expected:**
- Shows all historical jobs
- Filtering works correctly
- Includes job metadata (names, timestamps, status)

## Job Management Tests

### Test 10: Job Lifecycle Management
```
1. Submit a new embedding job for 500 sequences from dev.tsv
2. Immediately check its status
3. Wait 30 seconds and check status again
4. Get the job logs to see progress
5. If still running, wait for completion, then get results
```

**Expected:**
- Job progresses through states: pending → running → completed
- Status updates reflect real progress
- Logs show detailed execution steps

### Test 11: Cancel Job Test
```
1. Submit a large job with the full train.tsv file (32k sequences)
2. Immediately get the job_id
3. Wait 10 seconds, then cancel the job
4. Check the final status and logs
```

**Expected:**
- Job can be cancelled while running
- Status updates to "cancelled"
- Resources are cleaned up properly

## Batch Processing Tests

### Test 12: Batch DNA Embeddings
```
Submit a batch embedding job using submit_batch_dna_embeddings with multiple input files:
- Create two smaller test files from dev.tsv (split first 100 and second 100 sequences)
- Process both files in a single batch job
- Use different pooling strategies for comparison
```

**Expected:**
- Batch job processes multiple files
- Results are organized by input file
- Efficient parallel processing

## Real-World Scenarios

### Test 13: Complete Analysis Pipeline
```
Perform a complete DNA analysis workflow:

1. First, extract embeddings using the sync tool for a quick preview (50 sequences)
2. Then submit a background job for the full dataset analysis
3. While waiting, check the job status every 2 minutes
4. Once complete, compare the preview vs full results
5. Generate a summary of the key findings
```

**Expected:**
- Multi-step workflow executes smoothly
- Sync and async tools work together
- Results are consistent between preview and full analysis

### Test 14: Memory Management Test
```
Test memory efficiency by processing increasingly large batches:
1. 100 sequences with batch_size=8
2. 500 sequences with batch_size=16
3. 1000 sequences with batch_size=32

Monitor execution time and memory usage. Which batch size performs best?
```

**Expected:**
- Larger batch sizes generally faster
- Memory usage scales predictably
- No out-of-memory errors

### Test 15: File Format Flexibility
```
Test different input formats if supported:
1. Use the TSV format (current test data)
2. If FASTA format is supported, convert a sample and test
3. Test with different k-mer sizes (3, 4, 5, 6)
4. Test different pooling strategies (cls, mean, max)

Document which combinations work best for different use cases.
```

**Expected:**
- Multiple formats handled gracefully
- Parameter validation works correctly
- Performance varies by configuration as expected

## Performance Tests

### Test 16: Throughput Benchmark
```
Benchmark the embedding extraction performance:
1. Extract embeddings for exactly 1000 sequences
2. Measure execution time for sync vs async methods
3. Test with different batch sizes (8, 16, 32, 64)
4. Calculate sequences per second for each configuration

Which approach is fastest for medium-sized datasets?
```

**Expected:**
- Performance metrics collected successfully
- Clear performance differences between configurations
- Recommendations for optimal settings

### Test 17: Scalability Test
```
Test scalability with progressively larger datasets:
1. 100 sequences (should be very fast)
2. 1,000 sequences (dev.tsv subset)
3. 5,000 sequences (train.tsv subset)
4. Full train.tsv if time permits (32k sequences)

Track execution time, memory usage, and success rate. Is there a recommended maximum size?
```

**Expected:**
- Linear or sub-linear scaling
- Graceful handling of large datasets
- Clear resource usage patterns

## Error Recovery Tests

### Test 18: Fault Tolerance
```
Test error recovery scenarios:
1. Submit a job with corrupted input data
2. Submit a job with invalid parameters
3. Submit a job to a directory without write permissions
4. Submit a job, then delete the input file mid-processing

How does the system handle each error case?
```

**Expected:**
- Graceful error handling for all scenarios
- Clear error messages identifying the problem
- No system crashes or hangs

### Test 19: Concurrent Jobs Test
```
Test concurrent job processing:
1. Submit 3 different embedding jobs simultaneously
2. Monitor their progress in parallel
3. Verify all jobs complete successfully
4. Check for any resource conflicts or performance degradation
```

**Expected:**
- Multiple jobs can run concurrently
- No interference between jobs
- Resource usage is managed appropriately

## Final Integration Test

### Test 20: End-to-End Validation
```
Perform a complete end-to-end validation:

1. Start fresh with a new Claude Code session
2. Verify DNABERT MCP server is loaded and responsive
3. Execute one test from each category (sync, async, job management)
4. Confirm all outputs are valid and accessible
5. Clean up temporary files
6. Document any issues or unexpected behavior

This is the final validation that the MCP integration is ready for production use.
```

**Expected:**
- All basic functionality works correctly
- Integration is stable and reliable
- Ready for real-world usage

---

## Success Criteria

For each test:
- ✅ **Pass**: Tool executes without errors, returns expected results
- ⚠️ **Warning**: Tool works but with minor issues (slow performance, unclear messages)
- ❌ **Fail**: Tool throws errors, returns invalid results, or times out

## Overall Integration Success Criteria

- [ ] All sync tools execute successfully (Tests 3-5)
- [ ] Submit API workflow works end-to-end (Tests 6-9)
- [ ] Job management tools function correctly (Tests 10-11)
- [ ] Error handling is robust (Tests 5, 18)
- [ ] Performance is acceptable for intended use cases (Tests 13-17)
- [ ] Integration is stable under normal usage (Test 20)

## Notes for Testers

1. Run tests in order - some tests depend on previous ones
2. Save all output files for verification
3. Document actual execution times for performance tests
4. Note any error messages or unexpected behavior
5. Test on both small and large datasets when possible
6. Verify that output files contain valid data, not just that they exist