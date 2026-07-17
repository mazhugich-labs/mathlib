import unittest
import numpy as np

from mathlib.linalg.vector import Vector2, Vector3


class TestVector2(unittest.TestCase):

    def setUp(self):
        self.v1 = Vector2([1.0, 2.0])
        self.v2 = Vector2([3.0, 4.0])

    def test_init_with_valid_inputs(self):
        valid_inputs = [
            [1, 2],
            (3.0, 4.0),
            np.array([5, 6]),
            np.array([[7], [8]]),
        ]
        for data in valid_inputs:
            with self.subTest(data=data):
                v = Vector2(data)
                self.assertEqual(v.dim, 2)
                self.assertEqual(len(v.data), 2)

    def test_init_with_invalid_inputs_raises_ValueError(self):
        invalid = [
            [1, 2, 3],
            [[1, 2], [3, 4]],
            np.zeros((3, 3)),
        ]
        for data in invalid:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    Vector2(data)

    def test_add_with_valid_operands(self):
        for _ in range(5):
            a = np.random.rand(2) * 10
            b = np.random.rand(2) * 10
            v_a = Vector2(a)
            v_b = Vector2(b)
            result = v_a + v_b
            self.assertTrue(np.allclose(result.data, a + b))

    def test_add_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 + 5
        with self.assertRaises(TypeError):
            _ = self.v1 + "string"

    def test_sub_with_valid_operands(self):
        for _ in range(5):
            a = np.random.rand(2) * 10
            b = np.random.rand(2) * 10
            v_a = Vector2(a)
            v_b = Vector2(b)
            result = v_a - v_b
            self.assertTrue(np.allclose(result.data, a - b))

    def test_sub_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 - 10
        with self.assertRaises(TypeError):
            _ = self.v1 - [1, 2, 3]

    def test_mul_with_valid_operands(self):
        for scalar in [2, -3, 0.5, 1.0]:
            with self.subTest(scalar=scalar):
                result = self.v1 * scalar
                self.assertTrue(np.allclose(result.data, self.v1.data * scalar))

    def test_mul_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 * Vector2([1, 1])
        with self.assertRaises(TypeError):
            _ = self.v1 * "invalid"

    def test_div_with_valid_operands(self):
        for scalar in [2.0, 0.5, 10]:
            with self.subTest(scalar=scalar):
                result = self.v1 / scalar
                self.assertTrue(np.allclose(result.data, self.v1.data / scalar))

    def test_div_by_zero_raises_ZeroDivisionError(self):
        with self.assertRaises(ZeroDivisionError):
            _ = self.v1 / 0

    def test_div_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 / Vector2([1, 2])

    def test_add_inv(self):
        result = -self.v1
        self.assertTrue(np.allclose(result.data, -self.v1.data))

    def test_dot_product_with_valid_operands(self):
        for _ in range(5):
            a = np.random.rand(2) * 5
            b = np.random.rand(2) * 5
            v_a = Vector2(a)
            v_b = Vector2(b)
            self.assertAlmostEqual(v_a @ v_b, np.dot(a, b))

    def test_dot_product_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 @ 5

    def test_cross_product_with_valid_operands(self):
        for _ in range(5):
            a = np.random.rand(2) * 10
            b = np.random.rand(2) * 10
            v_a = Vector2(a)
            v_b = Vector2(b)
            expected = a[0] * b[1] - a[1] * b[0]
            self.assertAlmostEqual(v_a ^ v_b, expected)

    def test_cross_product_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 ^ 10

        with self.assertRaises(TypeError):
            _ = self.v1 ^ Vector3([1, 2, 3])

    def test_norm(self):
        for _ in range(5):
            data = np.random.rand(2) * 10
            v = Vector2(data)
            self.assertAlmostEqual(v.norm, np.linalg.norm(data))

    def test_normalized_with_non_zero_vectors(self):
        for _ in range(5):
            data = np.random.rand(2) * 10 + 0.1
            v = Vector2(data)
            normed = v.normalized()
            self.assertAlmostEqual(normed.norm, 1.0, places=6)

    def test_normalized_zero_vector_raises_ValueError(self):
        zero = Vector2([0.0, 0.0])
        with self.assertRaises(ValueError):
            zero.normalized()


class TestVector3(unittest.TestCase):

    def setUp(self):
        self.v1 = Vector3([1.0, 2.0, 3.0])
        self.v2 = Vector3([4.0, 5.0, 6.0])

    def test_cross_product_with_valid_operands(self):
        cross = self.v1 ^ self.v2
        expected = np.cross(self.v1.data, self.v2.data)
        self.assertTrue(np.allclose(cross.data, expected))

    def test_cross_product_with_invalid_operands_raises_TypeError(self):
        with self.assertRaises(TypeError):
            _ = self.v1 ^ [6, 1]

        with self.assertRaises(TypeError):
            _ = self.v1 ^ Vector2([2, 3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
