# MedusaFlow Test Suite

This directory contains comprehensive tests for the MedusaFlow project, organized by functionality and testing different aspects of the molecular generation pipeline.

## Directory Structure

```
test/
├── __init__.py              # Test package initialization
├── conftest.py             # Pytest configuration and fixtures
├── test_utils.py           # Test utilities and helper functions
├── test_design3.py         # Tests for Design3Mode (3D molecule generation)
├── test_docking.py         # Tests for DockingMode (ligand docking)
├── test_design2.py         # Tests for Design2Mode (2D molecule generation)
├── test_medusa_flow.py     # Integration tests for main orchestrator
├── README.md               # This file
└── output/                 # Test output directory
    ├── design3/            # Design3Mode test outputs
    ├── docking/            # DockingMode test outputs
    ├── design2/            # Design2Mode test outputs
    └── medusa_flow/        # Integration test outputs
```

## Test Categories

### 1. Unit Tests
- **Dataset Preparation**: Test dataset creation and preprocessing
- **Utility Functions**: Test helper functions and data processing
- **Argument Validation**: Test command-line argument parsing and validation

### 2. Integration Tests
- **Mode Classes**: Test individual mode classes (Design3Mode, DockingMode, Design2Mode)
- **Model Auto-detection**: Test `pick_latest` functionality for automatic model selection
- **End-to-End Pipeline**: Test complete workflows from input to output

### 3. Database Tests
- **Real Data**: Tests using actual database entries (marked with `@pytest.mark.slow`)
- **Synthetic Data**: Tests using generated test data for faster execution

## Running Tests

### Prerequisites

1. **Install pytest**:
   ```bash
   pip install pytest pytest-mock
   ```

2. **Set up the environment**:
   ```bash
   # Make sure you're in the project root
   cd /path/to/medusa_flow
   
   # Ensure Python path includes the project
   export PYTHONPATH=$PYTHONPATH:$(pwd)
   ```

### Running All Tests

```bash
# Run all tests
pytest test/

# Run with verbose output
pytest test/ -v

# Run with coverage
pytest test/ --cov=src
```

### Running Specific Test Categories

```bash
# Run only fast tests (exclude database-dependent tests)
pytest test/ -m "not slow"

# Run only integration tests
pytest test/ -m "integration"

# Run only slow tests (database-dependent)
pytest test/ -m "slow"

# Run specific test files
pytest test/test_design3.py
pytest test/test_docking.py
pytest test/test_design2.py
pytest test/test_medusa_flow.py
```

### Running Individual Tests

```bash
# Run specific test function
pytest test/test_design3.py::test_design3_dataset_preparation

# Run with specific markers
pytest test/test_docking.py -m "not slow"
```

## Test Markers

- `@pytest.mark.slow`: Tests that require database access or are computationally expensive
- `@pytest.mark.integration`: Integration tests that test multiple components together
- `@pytest.mark.unit`: Unit tests for individual functions (default, no marker needed)

## Test Data

### Database Tests
Tests marked with `@pytest.mark.slow` use real data from the MOAD database:
- Require database connection and populated tables
- Use `get_random_pocket_ligand_pair()` to select test cases
- Skip automatically if database is unavailable

### Synthetic Tests
Fast tests use generated synthetic data:
- `create_simple_test_pocket()`: Creates basic protein pocket data
- `create_simple_test_ligand()`: Creates basic ligand data
- No external dependencies, always available

## Test Fixtures

### Device Fixtures
- `device`: Automatically selects CUDA or CPU
- `set_deterministic_seed`: Sets random seeds for reproducibility

### Output Fixtures
- `test_output_dir`: Persistent test output directory
- `temp_output_dir`: Temporary directory for test outputs

## Expected Test Behavior

### Model Availability
Most tests will skip or fail gracefully when model checkpoints are not available:
- Tests check for "No matching checkpoint found" errors
- Automatically skip when models are missing
- Focus on testing data processing and pipeline setup

### Database Availability
Database-dependent tests automatically skip when:
- Database connection fails
- Required tables are not populated
- No suitable test data is found

## Test Output

Test outputs are saved to `test/output/` with the following structure:
- Each test module has its own subdirectory
- Files are named with test identifiers for easy tracking
- Outputs include generated molecules, PDB files, and trajectories

## Debugging Tests

### Verbose Output
```bash
# Show detailed test output
pytest test/ -v -s

# Show print statements
pytest test/ -s
```

### Specific Test Debugging
```bash
# Run single test with full output
pytest test/test_design3.py::test_design3_dataset_preparation -v -s

# Drop into debugger on failure
pytest test/ --pdb
```

## Adding New Tests

### Test Structure
Follow the existing pattern:
1. Create test utilities in `test_utils.py`
2. Use appropriate fixtures from `conftest.py`
3. Mark tests with appropriate markers (`@pytest.mark.slow`, etc.)
4. Handle expected failures gracefully (missing models, database)

### Test Naming
- Test files: `test_<component>.py`
- Test functions: `test_<functionality>`
- Test classes: `Test<Component>` (if needed)

### Example Test Function
```python
@pytest.mark.integration
def test_new_functionality(device, set_deterministic_seed):
    """Test description"""
    try:
        # Test setup
        # Test execution
        # Assertions
        print("✓ Test passed")
    except Exception as e:
        if "expected_error" in str(e):
            pytest.skip("Expected condition not met")
        else:
            raise
```

## Continuous Integration

Tests are designed to work in CI environments:
- Automatically skip tests requiring unavailable resources
- Use synthetic data when possible
- Provide clear error messages for debugging
- Generate minimal output files for verification

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure `PYTHONPATH` includes project root
2. **Database Errors**: Database tests will skip if unavailable
3. **Model Errors**: Model-dependent tests will skip if checkpoints missing
4. **CUDA Errors**: Tests automatically fall back to CPU if CUDA unavailable

### Test Environment
```bash
# Check test environment
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
python -c "from src.utils import pick_latest; print('✓ Imports working')"
```
