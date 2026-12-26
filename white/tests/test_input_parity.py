"""Shared sensor contract, with no checkpoint, real images or target labels."""
import unittest
import numpy as np

from diagnostics.input_parity import check,disk


class ModelInputs(unittest.TestCase):
    def test_disk_and_flags(self):
        circle=disk()
        self.assertTrue(np.array_equal(circle,circle[::-1,::-1]))
        self.assertFalse(circle[0,0])
        domain=np.broadcast_to(circle,(4,640,640))
        fish=np.zeros((4,640,640,3),'u1')
        def screen(dtype,*shape):
            return np.zeros((720,1280,*shape),dtype)
        z,n,c=screen('f4'),screen('f2',3),screen('u1')
        k,m,a=screen('i4'),screen('f2',2),screen('u1',4)
        signals=np.zeros(6,'f4')
        inputs=fish,z,n,c,k,m,a,signals
        z[0,0],n[0,0],c[0,0],k[0,0]=9.,[0,0,-1],2,2
        a[0,0]=[5,0,0,1]
        self.assertEqual(check(inputs,True,domain)['lamp'],1)
        fish[0,0,0]=255
        with self.assertRaises(AssertionError):
            check(inputs,True,domain)
        fish[0,0,0]=0
        signals[0]=1.
        with self.assertRaises(AssertionError):
            check(inputs,True,domain)
        signals[3]=1.
        a[0,0,3]=3
        with self.assertRaises(AssertionError):
            check(inputs,True,domain)
        self.assertEqual(check(inputs,False,domain)['history'],1)
        c[0,0]=1
        with self.assertRaises(AssertionError):
            check(inputs,False,domain)


if __name__=='__main__':
    unittest.main()
